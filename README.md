# openai-sdk-tts

OpenAI-compatible **text-to-speech** for OmniVoice, served **torch-free** on ONNX
Runtime, as two containers:

| Module | Tech | Role |
|--------|------|------|
| `triton/` (serving) | Triton + Python backend (ONNX Runtime, **no PyTorch**) | Hosts `ChaosAIVision/omni-onnx-finetunned-vn-en` (`step.onnx` + `audio_decoder.onnx` + Qwen2 tokenizer) and the NumPy decode engine. Light: **no encoder, no Whisper** — it only consumes precomputed clone prompts |
| `src/` (`tts-server`) | Rust + Axum | OpenAI-compatible HTTP front exposing `POST /v1/audio/speech` |
| `ingest/` | FastAPI (ONNX Runtime + faster-whisper, **no PyTorch**) | On-demand voice enrollment: encodes a clip (`gluschenko/higgs-audio-v2-tokenizer-onnx`) + transcribes it, writing `<voice>.npy` / `<voice>.txt` into the shared `voices/`. **Not** part of the default deploy (compose profile `ingest`) |

```
client ──HTTP /v1/audio/speech──▶ tts-server (Rust :8080)
                                      │  POST /v2/models/omnivoice_tts/infer
                                      ▼
                                  Triton (:8000)
                                      └─ Python backend: tokenizer (transformers)
                                         → step.onnx ×32 (CFG decode loop, NumPy)
                                         → audio_decoder.onnx → 24 kHz waveform
```

The OmniVoice diffusion-LM decode loop (input construction, classifier-free
guidance, the 32-step MaskGIT-style unmasking, duration estimation, decode) is
ported to NumPy in `triton/model_repository/omnivoice_tts/1/engine.py`; the two
neural forwards are ONNX. **No torch in the serving container.**

## Ports

The existing `openai-sdk-voice` stack uses `8844-8847`, so this stack uses a
separate block:

| Service | Host port | Container |
|---------|-----------|-----------|
| `tts-server` (Rust API) | **8950** | 8080 |
| Triton HTTP | 8951 | 8000 |
| Triton gRPC | 8952 | 8001 |
| Triton metrics | 8953 | 8002 |

## Quick start

```bash
cd openai-sdk-tts
cp .env.example .env          # optional: API_KEYS, default voice, etc.

# One-time: fetch the ONNX weights (~3 GB, git-ignored) so the stack runs fully
# local — `docker compose down`/`up` never re-downloads.
#   generator -> triton/model_repository/omnivoice_tts/1/onnx/  (in the model repo)
#   encoder   -> models/encoder/  (for the ingest service)
./download_models.sh

# Build + start serving (triton + tts-server). The generator ONNX is read from
# the model repository; it falls back to an HF download only if absent.
docker compose up -d --build

curl http://localhost:8951/v2/health/ready
curl http://localhost:8950/health
```

> The generator ONNX is bundled **inside the Triton model repository**
> (`omnivoice_tts/1/onnx/`, git-ignored), so it survives `docker compose down`
> with no re-download. `son-tung` ships pre-enrolled
> (`voices/.../son-tung.npy` + `.txt`). To add your own voices, see
> [Voice ingest](#voice-ingest-enrollment).

## Modes

Both modes are **fully torch-free** (ONNX Runtime + a HuggingFace tokenizer):

- **Voice cloning** — enroll a voice once via the **ingest** service (below); it
  writes `<voice>.npy` (8-codebook prompt) + `<voice>.txt` (reference transcript)
  into `voices/`. The serving backend prefills **both** for the step model and
  picks new voices up lazily (no restart). The transcript is required: OmniVoice
  cloning conditions on an aligned (reference-text → reference-voice) pair, so a
  missing/garbled ref text degrades the clone to noise.
- **Voice design / auto voice** — request a `voice` with no reference clip (or
  none) and optionally pass `instruct`.

> Compatibility note: the Higgs encoder (`gluschenko/...`) and the generator's
> decoder (`ChaosAIVision/...`) share the same 8-codebook audio space — verified
> by re-encoding/decoding a reference clip back to clean speech.

## API

### `POST /v1/audio/speech`

```bash
curl -X POST http://localhost:8950/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <API_KEY if set>' \
  -d '{
        "model": "omnivoice",
        "voice": "son-tung",
        "input": "Xin chào, đây là test.",
        "response_format": "wav"
      }' \
  --output out.wav
```

| Field | Required | Notes |
|-------|----------|-------|
| `model` | yes | `omnivoice` / `tts-1` / `omnivoice_tts` — all route to the Triton model |
| `input` | yes | Text to synthesize |
| `voice` | no | Enrolled voice id → cloning; otherwise design/auto. Defaults to `DEFAULT_VOICE`. See [Voices](#voices) |
| `response_format` | no | `wav` (native), `pcm`, `flac`, `mp3`, `opus`, `aac`. Defaults to `DEFAULT_RESPONSE_FORMAT` |
| `speed` | no | Speaking speed factor (>1 faster) |
| `language` | no | OmniVoice language (`vi`, `en`, …); defaults to `OMNIVOICE_LANGUAGE` |
| `num_step` | no | Diffusion steps (quality/latency trade-off; default 32) |

WAV/PCM is the native 24 kHz mono PCM-16. `mp3`/`opus`/`aac` are transcoded in
the Triton backend via ffmpeg.

Also available: `GET /health`, `GET /v1/models`, `GET /v1/models/:id`.
Drop-in for the OpenAI SDK — see [`examples/tts_openai.py`](examples/tts_openai.py).

## Voices

Voices live under [`voices/`](voices) as `voices/<gender>/<region>/<age>/`,
mounted into both serving (`/voices`, read-only) and ingest (`/voices`, rw). Each
voice is addressable by filename stem (`son-tung`) or profile slug
(`male-north-middle`). Serving registers a voice when it finds a `<voice>.npy`
(produced by ingest) and reads `<voice>.txt` for the reference transcript.

## Voice ingest (enrollment)

The ingest service is **not** started by default — it carries the encoder and
Whisper so the serving stack stays light. Bring it up only when adding a voice:

```bash
docker compose --profile ingest up -d --build ingest   # :8954

# Enroll a voice (transcript auto-detected by faster-whisper):
curl -F file=@my_clip.mp3 -F voice=newvoice \
     -F gender=male -F region=north -F age=middle \
     http://localhost:8954/voices

# …or pass the transcript yourself to skip Whisper:
curl -F file=@my_clip.mp3 -F voice=newvoice -F ref_text="câu mẫu…" \
     http://localhost:8954/voices

curl http://localhost:8954/voices            # list
curl -X DELETE http://localhost:8954/voices/newvoice
```

This writes `<voice>.npy` + `<voice>.txt` into the shared `voices/` volume; the
serving backend serves the new `voice` on the next request — no restart. You can
stop the ingest service afterwards (`docker compose stop ingest`).

## Configuration

`tts-server` (Rust) env vars: `TRITON_URL`, `LISTEN_ADDR`, `REQUEST_TIMEOUT_SECS`,
`MAX_RETRIES`, `MAX_BODY_SIZE_MB`, `TTS_MODEL_NAME`, `DEFAULT_VOICE`,
`DEFAULT_RESPONSE_FORMAT`, `API_KEYS` (comma-separated; empty disables auth).

Serving (Triton) env vars: `ONNX_MODEL_REPO` (generator, default
`ChaosAIVision/omni-onnx-finetunned-vn-en`), `ONNX_MODEL_DIR` (local override),
`OMNIVOICE_LANGUAGE`, `OMNIVOICE_DEFAULT_VOICE`, `OMNIVOICE_VOICES_DIR`,
`OMNIVOICE_GREEDY` (`1` greedy decode — default & validated; `0` uses the
manifest's sampling temps), `HF_ENDPOINT`.

Ingest env vars: `ONNX_ENCODER_REPO` (default
`gluschenko/higgs-audio-v2-tokenizer-onnx`), `ONNX_ENCODER_DIR` (local override),
`VOICES_DIR`, `WHISPER_MODEL` (default `small`), `WHISPER_LANGUAGE`,
`WHISPER_DEVICE` / `WHISPER_COMPUTE` (default `cpu` / `int8`), `HF_ENDPOINT`.

## Validation status

- ✅ Torch-free engine validated end-to-end on CPU: synthesizes correct,
  intelligible Vietnamese speech. `onnxruntime` + `transformers` tokenizer +
  NumPy, **zero torch**.
- ✅ **Voice cloning works** (confirmed by ear): `son-tung.mp3` → Higgs encoder
  ONNX → prompt codes, + faster-whisper ref transcript, + greedy decode →
  intelligible speech in the cloned voice. Two gotchas were essential and are
  now baked in: **greedy decode** (gumbel sampling garbled the audio) and a
  **reference transcript** (cloning without ref_text produced noise).
- ✅ Rust front compiles (`cargo check`).
- ⚠️ Not yet run on GPU / via full `docker compose up` (needs the GPU host);
  validation above was CPU.
