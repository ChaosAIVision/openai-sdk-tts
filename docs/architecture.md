# Architecture

Torch-free OmniVoice TTS on ONNX Runtime, OpenAI-compatible.

## Components

| Module | Tech | Role |
|--------|------|------|
| `src/` (`tts-server`) | Rust + Axum | OpenAI-compatible HTTP front: `POST /v1/audio/speech`, `/v1/models`, `/health`. Forwards to Triton over the v2 HTTP protocol (audio passed as base64 in a BYTES tensor). |
| `triton/` (serving) | Triton + Python backend (ONNX Runtime, **no PyTorch**) | Runs the generation engine. Reads precomputed clone prompts. No encoder, no Whisper. |
| `ingest/` | FastAPI (ONNX Runtime + faster-whisper, **no PyTorch**) | On-demand voice enrollment. **Not** in the default deploy (compose profile `ingest`). |

## Models in use

| Purpose | Model | Where |
|---------|-------|-------|
| Generation (step + decoder + tokenizer) | `ChaosAIVision/omni-onnx-finetunned-vn-en` (VN finetuned; manifest id `tritueviet/...`) | `triton/model_repository/omnivoice_tts/1/onnx/` (bundled, git-ignored) |
| Clone audio encoder (waveform → codes) | `gluschenko/higgs-audio-v2-tokenizer-onnx` | `models/encoder/` (ingest only) |
| Reference transcription | faster-whisper (`small` default, CTranslate2) | downloaded at first ingest |

The generator export ships a **per-step** transformer (`omnivoice_step.onnx`) +
audio **decoder** (`audio_decoder.onnx`) + Qwen2 tokenizer. It has **no audio
encoder** — that gap is filled by the gluschenko Higgs encoder. The two share the
same 8-codebook / 1025-vocab / 24 kHz / 25 fps audio space (verified: encode a
clip with the Higgs encoder, decode with the generator's decoder → clean speech).

## Data flow

```
ENROLL (ingest, on demand):
  clip.mp3 ──ffmpeg 24k mono──▶ Higgs encoder.onnx ──▶ <voice>.npy  (codes [8,T])
                              └▶ faster-whisper ─────▶ <voice>.txt  (ref text)
        (written into the shared voices/ volume)

SERVE (per request, torch-free):
  text ─▶ Qwen2 tokenizer ─┐
  <voice>.npy + .txt ──────┼─▶ step.onnx ×32 (greedy CFG decode, NumPy loop)
                           │         └─▶ audio codes [8,T]
                           ▼
                    audio_decoder.onnx ─▶ 24 kHz waveform ─▶ wav/mp3/…
```

The 32-step iterative decode (MaskGIT-style unmasking + classifier-free guidance)
is a NumPy port of OmniVoice's `_generate_iterative`, living in
`triton/model_repository/omnivoice_tts/1/engine.py`. Only the neural forwards are
ONNX; the orchestration (tokenize, schedule, sampling, CFG, decode) is Python.
This is why the model **must** run in a Triton *python* backend, not the native
`onnxruntime_onnx` platform — a single ONNX graph cannot express a 32-step loop
with a tokenizer and sampling in between.

## Two non-obvious fixes (both required for correct audio)

1. **Greedy decode.** The export's generation defaults include
   `positionTemperature: 5.0` (Gumbel position sampling). In NumPy this garbled
   the audio. The serving default forces greedy
   (`position_temperature = class_temperature = 0`); set `OMNIVOICE_GREEDY=0` to
   restore the manifest temperatures.

2. **Reference transcript (ref_text).** OmniVoice cloning conditions on an
   *aligned* (reference-text → reference-voice) pair. Cloning with `ref_text=None`
   produced noise. OmniVoice's own code auto-transcribes with Whisper
   (`omnivoice.py:683`); we mirror that with faster-whisper in the ingest service
   and cache the result as `<voice>.txt`. Voice-design / auto-voice need no
   reference and were never affected.

## File map

```
openai-sdk-tts/
├── src/                              # Rust OpenAI-compatible front (unchanged across pivots)
├── triton/
│   ├── Dockerfile                    # serving image (onnxruntime-gpu + transformers, no torch)
│   └── model_repository/omnivoice_tts/
│       ├── config.pbtxt              # backend: python, max_batch_size 1, KIND_GPU
│       └── 1/
│           ├── model.py              # Triton backend: ORT sessions, voice registry, encode out
│           ├── engine.py             # NumPy decode engine (32-step CFG loop)
│           ├── duration.py           # rule-based duration estimator (from OmniVoice)
│           └── onnx/                 # bundled generator ONNX (git-ignored, ~2.5 GB)
├── ingest/                           # FastAPI enrollment service (encoder + whisper)
├── models/encoder/                   # bundled Higgs encoder ONNX (git-ignored)
├── voices/<gender>/<region>/<age>/   # reference clips + <voice>.npy/.txt
└── download_models.sh                # repopulate ONNX from HF
```
