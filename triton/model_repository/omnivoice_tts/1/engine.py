"""Torch-free ONNX inference engine for OmniVoice TTS.

This is a faithful NumPy port of the parts of
``omnivoice/models/omnivoice.py`` that live *outside* the model ``forward``:
input construction, classifier-free-guidance batching, the N-step iterative
("MaskGIT"-style) audio-token decoding loop, and post-processing. The two
neural forwards are delegated to ONNX Runtime sessions exported from the same
model:

  * ``step.onnx``          forward(input_ids[b,8,seq], audio_mask[b,seq],
                            attention_mask[b,1,seq,seq]) -> logits[b,8,seq,1025]
  * ``audio_decoder.onnx`` audio_codes[1,8,frames] -> audio_values[1,1,samples]

Text tokenization uses a HuggingFace fast tokenizer (Qwen2), which needs no
GPU and no PyTorch. Line references below point at the original implementation
this code mirrors.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from duration import RuleDurationEstimator


@dataclass
class GenConfig:
    """Mirror of ``OmniVoiceGenerationConfig`` (omnivoice.py:98)."""

    num_step: int = 32
    guidance_scale: float = 2.0
    t_shift: float = 0.1
    layer_penalty_factor: float = 5.0
    position_temperature: float = 5.0
    class_temperature: float = 0.0
    denoise: bool = True


# --- non-verbal tag handling (omnivoice.py:1521) --------------------------
_NONVERBAL_PATTERN = re.compile(
    r"\[(laughter|sigh|confirmation-en|question-en|question-ah|question-oh|"
    r"question-ei|question-yi|surprise-ah|surprise-oh|surprise-wa|"
    r"surprise-yo|dissatisfaction-hnn)\]"
)


def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def _log_softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    return x - np.log(np.sum(np.exp(x), axis=axis, keepdims=True))


def _gumbel_sample(logits, temperature, rng):
    """omnivoice.py:1502 — add Gumbel noise to scaled logits."""
    scaled = logits / temperature
    u = rng.random(scaled.shape).astype(np.float32)
    gumbel = -np.log(-np.log(u + 1e-10) + 1e-10)
    return scaled + gumbel


def _filter_top_k(logits, ratio=0.1):
    """omnivoice.py:1494 — keep top ``ratio`` fraction of the vocab, -inf rest."""
    vocab = logits.shape[-1]
    k = math.ceil(ratio * vocab)
    out = np.full_like(logits, -np.inf)
    idx = np.argpartition(-logits, k - 1, axis=-1)[..., :k]
    np.put_along_axis(out, idx, np.take_along_axis(logits, idx, axis=-1), axis=-1)
    return out


def encode_reference(encoder_session, waveform, chunk=24000):
    """Encode a mono 24 kHz waveform into OmniVoice audio codes [8, T].

    The Higgs ONNX encoder (gluschenko/higgs-audio-v2-tokenizer-onnx) takes a
    fixed ``input_values[1, 1, 24000]`` (one second), so the reference clip is
    split into 1 s chunks (last one zero-padded) and the per-chunk codes are
    concatenated along time. Output codes are int64 in [0, 1023], directly
    usable as a voice-clone prompt for the step model.
    """
    in_name = encoder_session.get_inputs()[0].name
    out_name = encoder_session.get_outputs()[0].name
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    parts = []
    for s in range(0, max(len(wav), 1), chunk):
        seg = wav[s:s + chunk]
        if len(seg) < chunk:
            seg = np.pad(seg, (0, chunk - len(seg)))
        out = encoder_session.run([out_name], {in_name: seg[None, None].astype(np.float32)})[0]
        parts.append(np.asarray(out[0], dtype=np.int64))  # [8, frames]
    return np.concatenate(parts, axis=1) if parts else None


def _get_time_steps(num_step, t_shift):
    """omnivoice.py:1509 — shifted linear timestep schedule."""
    t = np.linspace(0.0, 1.0, num_step + 1, dtype=np.float64)
    return t_shift * t / (1.0 + (t_shift - 1.0) * t)


def _combine_text(text, ref_text=None):
    """omnivoice.py:1568."""
    full = (ref_text.strip() + " " + text.strip()) if ref_text else text.strip()
    full = re.sub(r"[\r\n]+", "", full)
    full = full.replace("（", "(").replace("）", ")")
    full = re.sub(r"[ \t]+", " ", full)
    chinese = r"[一-鿿]"
    full = re.sub(rf"(?<={chinese})\s+|\s+(?={chinese})", "", full)
    return full


def _tokenize_with_nonverbal_tags(text, tokenizer):
    """omnivoice.py:1528 — tokenize, isolating non-verbal tags. Returns 1-D list."""
    parts, last = [], 0
    for m in _NONVERBAL_PATTERN.finditer(text):
        if m.start() > last:
            ids = tokenizer(text[last:m.start()], add_special_tokens=False).input_ids
            if ids:
                parts.append(ids)
        tag = tokenizer(m.group(), add_special_tokens=False).input_ids
        if tag:
            parts.append(tag)
        last = m.end()
    if last < len(text):
        ids = tokenizer(text[last:], add_special_tokens=False).input_ids
        if ids:
            parts.append(ids)
    if not parts:
        return list(tokenizer(text).input_ids)
    combined = []
    for p in parts:
        combined.extend(p)
    return combined


class OmniOnnxEngine:
    """Single-item (batch=1) OmniVoice TTS over ONNX Runtime, NumPy-only."""

    def __init__(
        self,
        step_session,
        decoder_session,
        tokenizer,
        num_codebooks=8,
        audio_vocab_size=1025,
        audio_mask_id=1024,
        sampling_rate=24000,
    ):
        self.step = step_session
        self.decoder = decoder_session
        self.tokenizer = tokenizer
        self.C = num_codebooks
        self.audio_vocab_size = audio_vocab_size
        self.audio_mask_id = audio_mask_id
        self.sampling_rate = sampling_rate
        self.duration_estimator = RuleDurationEstimator()

        # Cache ONNX I/O names.
        self._step_in = [i.name for i in step_session.get_inputs()]
        self._step_out = step_session.get_outputs()[0].name
        self._dec_in = decoder_session.get_inputs()[0].name
        self._dec_out = decoder_session.get_outputs()[0].name

    # --- public API -------------------------------------------------------
    def synthesize(
        self,
        text,
        language=None,
        instruct=None,
        ref_audio_tokens: Optional[np.ndarray] = None,
        ref_text=None,
        speed=1.0,
        gen_config: Optional[GenConfig] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        cfg = gen_config or GenConfig()
        rng = np.random.default_rng(seed)

        num_ref = int(ref_audio_tokens.shape[-1]) if ref_audio_tokens is not None else None
        num_target = self._estimate_target_tokens(text, ref_text, num_ref, speed)

        denoise = cfg.denoise and ref_audio_tokens is not None
        input_ids, audio_mask, cond_audio_start = self._prepare_inputs(
            text, num_target, ref_text, ref_audio_tokens, language, instruct, denoise
        )
        codes = self._iterative_decode(
            input_ids, audio_mask, cond_audio_start, num_target, cfg, rng
        )
        return self._decode_audio(codes)

    # --- input construction (omnivoice.py:1064) ---------------------------
    def _prepare_inputs(
        self, text, num_target, ref_text, ref_audio_tokens, lang, instruct, denoise
    ):
        style_text = ""
        if denoise and ref_audio_tokens is not None:
            style_text += "<|denoise|>"
        style_text += f"<|lang_start|>{lang or 'None'}<|lang_end|>"
        style_text += f"<|instruct_start|>{instruct or 'None'}<|instruct_end|>"
        style_ids = list(self.tokenizer(style_text).input_ids)

        wrapped = f"<|text_start|>{_combine_text(text, ref_text)}<|text_end|>"
        text_ids = _tokenize_with_nonverbal_tags(wrapped, self.tokenizer)

        def repeat_layers(ids_1d):
            return np.tile(np.asarray(ids_1d, dtype=np.int64), (self.C, 1))

        parts = [repeat_layers(style_ids), repeat_layers(text_ids)]
        if ref_audio_tokens is not None:
            parts.append(np.asarray(ref_audio_tokens, dtype=np.int64))
        target = np.full((self.C, num_target), self.audio_mask_id, dtype=np.int64)
        parts.append(target)

        input_ids = np.concatenate(parts, axis=1)[None]  # [1, C, seq]
        total = input_ids.shape[2]
        cond_audio_start = total - num_target
        if ref_audio_tokens is not None:
            cond_audio_start -= int(ref_audio_tokens.shape[-1])

        audio_mask = np.zeros((1, total), dtype=bool)
        audio_mask[0, cond_audio_start:] = True
        return input_ids, audio_mask, cond_audio_start

    def _estimate_target_tokens(self, text, ref_text, num_ref_audio_tokens, speed):
        """omnivoice.py:1035."""
        if not num_ref_audio_tokens or not ref_text:
            ref_text, num_ref_audio_tokens = "Nice to meet you.", 25
        est = self.duration_estimator.estimate_duration(text, ref_text, num_ref_audio_tokens)
        if speed and speed > 0 and speed != 1.0:
            est = est / speed
        return max(1, int(est))

    # --- the forward (step.onnx) ------------------------------------------
    def _run_step(self, input_ids, audio_mask, attention_mask):
        feeds = {
            "input_ids": input_ids.astype(np.int64),
            "audio_mask": audio_mask,
            "attention_mask": attention_mask,
        }
        feeds = {k: v for k, v in feeds.items() if k in self._step_in}
        return self.step.run([self._step_out], feeds)[0].astype(np.float32)

    def _forward(self, input_ids, audio_mask):
        seq = input_ids.shape[2]
        attn = np.ones((1, 1, seq, seq), dtype=bool)
        return self._run_step(input_ids, audio_mask, attn)

    # --- iterative decode (omnivoice.py:1145) -----------------------------
    def _iterative_decode(self, cond_ids, cond_mask, cond_audio_start, num_target, cfg, rng):
        C = self.C
        c_len = cond_ids.shape[2]

        # Unconditional branch = the masked target region only (input_ids[..., -u:]).
        uncond_ids = cond_ids[:, :, c_len - num_target:].copy()
        uncond_mask = cond_mask[:, c_len - num_target:].copy()

        tokens = np.full((C, num_target), self.audio_mask_id, dtype=np.int64)  # [C, T]

        timesteps = _get_time_steps(cfg.num_step, cfg.t_shift)
        total_mask = num_target * C
        rem, schedule = total_mask, []
        for step in range(cfg.num_step):
            if step == cfg.num_step - 1:
                num = rem
            else:
                num = min(math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
            schedule.append(int(num))
            rem -= int(num)

        layer_ids = np.arange(C, dtype=np.float32).reshape(C, 1)  # [C, 1]

        for step in range(cfg.num_step):
            k = schedule[step]
            if k <= 0:
                continue

            logits_c = self._forward(cond_ids, cond_mask)          # [1, C, c_len, V]
            logits_u = self._forward(uncond_ids, uncond_mask)      # [1, C, T, V]
            c_logits = logits_c[0, :, c_len - num_target:c_len, :]  # [C, T, V]
            u_logits = logits_u[0, :, :num_target, :]              # [C, T, V]

            pred_tokens, scores = self._predict_with_scoring(c_logits, u_logits, cfg)
            scores = scores - layer_ids * cfg.layer_penalty_factor  # [C, T]
            if cfg.position_temperature > 0.0:
                scores = _gumbel_sample(scores, cfg.position_temperature, rng)

            # Never re-select already-unmasked positions.
            scores = np.where(tokens != self.audio_mask_id, -np.inf, scores)

            flat_scores = scores.reshape(-1)
            topk = np.argpartition(-flat_scores, k - 1)[:k]
            flat_tokens = tokens.reshape(-1).copy()
            flat_pred = pred_tokens.reshape(-1)
            flat_tokens[topk] = flat_pred[topk]
            tokens = flat_tokens.reshape(C, num_target)

            # Write the freshly chosen tokens back into both branches.
            cond_ids[0, :, c_len - num_target:c_len] = tokens
            uncond_ids[0, :, :num_target] = tokens

        return tokens  # [C, T]

    def _predict_with_scoring(self, c_logits, u_logits, cfg):
        """omnivoice.py:1299 — CFG combine + token prediction + confidence."""
        if cfg.guidance_scale != 0:
            c_lp = _log_softmax(c_logits, axis=-1)
            u_lp = _log_softmax(u_logits, axis=-1)
            log_probs = _log_softmax(c_lp + cfg.guidance_scale * (c_lp - u_lp), axis=-1)
        else:
            log_probs = _log_softmax(c_logits, axis=-1)

        log_probs[..., self.audio_mask_id] = -np.inf

        if cfg.class_temperature > 0.0:
            filtered = _filter_top_k(log_probs, ratio=0.1)
            pred = _gumbel_sample(filtered, cfg.class_temperature, np.random.default_rng()).argmax(-1)
        else:
            pred = log_probs.argmax(-1)

        confidence = log_probs.max(axis=-1)
        return pred.astype(np.int64), confidence.astype(np.float32)

    # --- decode codes -> waveform (audio_decoder.onnx) --------------------
    def _decode_audio(self, codes):
        audio_codes = codes[None].astype(np.int64)  # [1, C, T]
        audio = self.decoder.run([self._dec_out], {self._dec_in: audio_codes})[0]
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        return self._post_process(audio)

    def _post_process(self, audio):
        """Light, torch-free post: peak-normalize + short fade in/out."""
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-6:
            audio = audio / peak * 0.95
        fade = min(int(0.005 * self.sampling_rate), audio.size // 2)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            audio[:fade] *= ramp
            audio[-fade:] *= ramp[::-1]
        return audio.astype(np.float32)
