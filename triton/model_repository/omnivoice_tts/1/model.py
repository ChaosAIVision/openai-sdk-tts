"""Triton Python backend: OmniVoice TTS on ONNX Runtime (torch-free, light).

Serving only — it consumes **precomputed** voice-clone artifacts and never loads
an audio encoder or Whisper:

  * generation : ChaosAIVision/omni-onnx-finetunned-vn-en
                 (step.onnx + audio_decoder.onnx + Qwen2 tokenizer)
  * clone prompt: `<voice>.npy` (8-codebook codes) + `<voice>.txt` (ref text),
                  produced by the separate `ingest` service and dropped under the
                  shared voices dir. New voices are picked up lazily — no restart.

A request for a `voice` with no `.npy` falls back to voice-design / auto-voice.

Protocol (unchanged, so the Rust front is untouched):
  inputs:  text (BYTES), params_json (BYTES, optional)
  outputs: audio_b64 (BYTES), meta_json (BYTES)
"""

import base64
import io
import json
import os
import threading

import numpy as np
import soundfile as sf
import triton_python_backend_utils as pb_utils

from engine import GenConfig, OmniOnnxEngine


def _slug(parts):
    return "-".join(p for p in parts if p)


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(args["model_config"])
        params = {k: v.get("string_value", "") for k, v in cfg.get("parameters", {}).items()}
        self.logger = pb_utils.Logger

        self.default_language = os.environ.get(
            "OMNIVOICE_LANGUAGE", params.get("language", "vi")
        )
        self.default_voice = os.environ.get(
            "OMNIVOICE_DEFAULT_VOICE", params.get("default_voice", "")
        )

        self.model_dir = os.path.join(args["model_repository"], args["model_version"])
        onnx_dir = self._resolve_repo(params, os.path.join(self.model_dir, "onnx"))
        manifest = self._load_manifest(onnx_dir)

        import onnxruntime as ort

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        self.logger.log_info(f"[omnivoice_tts] ORT providers: {providers}")

        ent = manifest.get("entrypoints", {})
        step_sess = ort.InferenceSession(
            os.path.join(onnx_dir, ent.get("step", "omnivoice_step.onnx")), providers=providers
        )
        dec_sess = ort.InferenceSession(
            os.path.join(onnx_dir, ent.get("audioDecoder", "audio_decoder.onnx")), providers=providers
        )
        tok_dir = os.path.join(onnx_dir, ent.get("tokenizer", "tokenizer"))

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=False)

        self.engine = OmniOnnxEngine(
            step_session=step_sess,
            decoder_session=dec_sess,
            tokenizer=tokenizer,
            num_codebooks=int(manifest.get("numAudioCodebooks", 8)),
            audio_vocab_size=int(manifest.get("audioVocabSize", 1025)),
            audio_mask_id=int(manifest.get("audioMaskId", 1024)),
            sampling_rate=int(manifest.get("sampleRate", 24000)),
        )
        self.sampling_rate = self.engine.sampling_rate

        gd = manifest.get("generationDefaults", {})
        self.gen_defaults = GenConfig(
            num_step=int(gd.get("numStep", 32)),
            guidance_scale=float(gd.get("guidanceScale", 2.0)),
            t_shift=float(gd.get("tShift", 0.1)),
            layer_penalty_factor=float(gd.get("layerPenaltyFactor", 5.0)),
            position_temperature=float(gd.get("positionTemperature", 5.0)),
            class_temperature=float(gd.get("classTemperature", 0.0)),
        )
        # Greedy decode is the validated-stable default (gumbel position/class
        # sampling can garble audio). OMNIVOICE_GREEDY=0 restores manifest temps.
        if os.environ.get("OMNIVOICE_GREEDY", "1") == "1":
            self.gen_defaults.position_temperature = 0.0
            self.gen_defaults.class_temperature = 0.0

        self.voices_dir = os.environ.get(
            "OMNIVOICE_VOICES_DIR", params.get("voices_dir", "/voices")
        )
        self._npy_cache = {}   # npy abs path -> {"codes", "ref_text"}
        self.prompts = {}      # voice key -> entry  (rebuilt by _scan_voices)
        self._scan_voices()
        self.logger.log_info(
            f"[omnivoice_tts] voices: {sorted(set(self.prompts))} | "
            f"greedy={self.gen_defaults.position_temperature == 0.0}"
        )
        self.lock = threading.Lock()
        self.logger.log_info(f"[omnivoice_tts] ready. sampling_rate={self.sampling_rate}")

    # --- asset resolution -------------------------------------------------
    def _resolve_repo(self, params, default_dir):
        # Prefer a local ONNX dir (env override, config param, or the bundled
        # `<model>/<version>/onnx` shipped in the model repository). Only fall
        # back to a Hugging Face download if none has a manifest.json.
        for cand in (
            os.environ.get("ONNX_MODEL_DIR", "").strip(),
            params.get("onnx_model_dir", "").strip(),
            default_dir,
        ):
            if cand and os.path.isfile(os.path.join(cand, "manifest.json")):
                self.logger.log_info(f"[omnivoice_tts] using local ONNX dir {cand}")
                return cand
        repo = os.environ.get(
            "ONNX_MODEL_REPO",
            params.get("onnx_model_repo", "ChaosAIVision/omni-onnx-finetunned-vn-en"),
        )
        from huggingface_hub import snapshot_download

        self.logger.log_info(f"[omnivoice_tts] downloading {repo}")
        return snapshot_download(repo_id=repo)

    @staticmethod
    def _load_manifest(onnx_dir):
        path = os.path.join(onnx_dir, "manifest.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    # --- voice registry (precomputed artifacts, lazily refreshed) ---------
    def _scan_voices(self):
        """(Re)build the voice→prompt map from `<voice>.npy` (+ `.txt`) on disk.

        Files already loaded stay cached; only new `.npy` files are read, so a
        rescan triggered by a cache miss is cheap. New voices dropped in by the
        ingest service therefore become available without a Triton restart.
        """
        registry = {}
        if not os.path.isdir(self.voices_dir):
            self.prompts = registry
            return
        for root, _dirs, files in os.walk(self.voices_dir):
            for fn in files:
                stem, ext = os.path.splitext(fn)
                if ext.lower() != ".npy":
                    continue
                npy = os.path.join(root, fn)
                entry = self._npy_cache.get(npy)
                if entry is None:
                    try:
                        codes = np.load(npy).astype(np.int64)
                    except Exception as exc:  # noqa: BLE001
                        self.logger.log_warn(f"[omnivoice_tts] bad npy {npy}: {exc!r}")
                        continue
                    txt = os.path.join(root, stem + ".txt")
                    ref_text = None
                    if os.path.isfile(txt):
                        with open(txt, "r", encoding="utf-8") as f:
                            ref_text = f.read().strip() or None
                    entry = {"codes": codes, "ref_text": ref_text}
                    self._npy_cache[npy] = entry
                rel = os.path.relpath(root, self.voices_dir)
                parts = [] if rel == "." else rel.split(os.sep)
                registry[stem.lower()] = entry
                if parts:
                    registry[_slug(parts).lower()] = entry
        self.prompts = registry

    def _prompt_for(self, voice):
        key = (voice or self.default_voice or "").strip().lower()
        if not key:
            return None, None
        entry = self.prompts.get(key)
        if entry is None:
            self._scan_voices()  # a new voice may have been ingested since startup
            entry = self.prompts.get(key)
        if entry is None:
            return None, None
        return entry["codes"], entry["ref_text"]

    # --- inference --------------------------------------------------------
    @staticmethod
    def _read_str(request, name):
        tensor = pb_utils.get_input_tensor_by_name(request, name)
        if tensor is None:
            return None
        raw = tensor.as_numpy().flatten()[0]
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                responses.append(self._handle(request))
            except Exception as exc:  # noqa: BLE001
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(f"tts failed: {exc!r}")
                    )
                )
        return responses

    def _handle(self, request):
        text = self._read_str(request, "text") or ""
        if not text.strip():
            raise ValueError("empty 'text' input")

        raw_params = self._read_str(request, "params_json")
        params = {}
        if raw_params:
            try:
                params = json.loads(raw_params)
            except json.JSONDecodeError:
                params = {}

        language = params.get("language") or self.default_language
        voice = params.get("voice")
        instruct = params.get("instruct")
        speed = float(params["speed"]) if params.get("speed") is not None else 1.0
        fmt = (params.get("response_format") or "wav").lower()

        gen = GenConfig(**vars(self.gen_defaults))
        if params.get("num_step") is not None:
            gen.num_step = int(params["num_step"])

        ref_codes, ref_text = self._prompt_for(voice)

        with self.lock:
            audio = self.engine.synthesize(
                text=text,
                language=language,
                instruct=instruct,
                ref_audio_tokens=ref_codes,
                ref_text=ref_text,
                speed=speed,
                gen_config=gen,
            )

        data, mime = self._encode(audio, fmt)
        meta = {
            "mime": mime,
            "format": fmt,
            "voice": voice or self.default_voice or "",
            "cloned": ref_codes is not None,
            "sampling_rate": self.sampling_rate,
            "duration": round(len(audio) / self.sampling_rate, 3),
        }
        b64 = base64.b64encode(data).decode("ascii")
        return pb_utils.InferenceResponse(
            output_tensors=[
                pb_utils.Tensor("audio_b64", np.array([[b64.encode()]], dtype=object)),
                pb_utils.Tensor(
                    "meta_json", np.array([[json.dumps(meta).encode()]], dtype=object)
                ),
            ]
        )

    def _encode(self, audio, fmt):
        sr = self.sampling_rate
        if fmt == "pcm":
            return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes(), "audio/pcm"
        if fmt in ("wav", ""):
            buf = io.BytesIO()
            sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
            return buf.getvalue(), "audio/wav"
        if fmt == "flac":
            buf = io.BytesIO()
            sf.write(buf, audio, sr, format="FLAC")
            return buf.getvalue(), "audio/flac"

        from pydub import AudioSegment

        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        seg = AudioSegment(pcm, frame_rate=sr, sample_width=2, channels=1)
        buf = io.BytesIO()
        if fmt == "opus":
            seg.export(buf, format="opus")
            return buf.getvalue(), "audio/opus"
        if fmt == "aac":
            seg.export(buf, format="adts")
            return buf.getvalue(), "audio/aac"
        seg.export(buf, format="mp3")
        return buf.getvalue(), "audio/mpeg"

    def finalize(self):
        self.engine = None
