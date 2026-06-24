# Deployment (current, live)

OmniVoice TTS is deployed by **sharing the existing ASR Triton** at
`deploy/openai-sdk-voice`, with the Rust front deployed separately.

## Topology

```
client ──/v1/audio/speech──▶ tts-server (Rust)         :8950   ─┐
                                                                 │ http://triton:8000
ASR client ──/v1/audio/...──▶ voice-server (Rust ASR)  :8847 ──▶ shared Triton :8844
                                                                 ├─ ASR models (KIND_CPU, CPU)
                                                                 └─ omnivoice_tts (KIND_GPU, L40S)
```

All three run as containers on the docker network `openai-sdk-voice_default`.

| Container | Port | Role |
|-----------|------|------|
| `openai-sdk-voice-triton-1` | 8844/45/46 | Shared Triton: ASR (CPU) + `omnivoice_tts` (GPU) |
| `openai-sdk-voice-voice-server-1` | 8847 | ASR OpenAI-compatible front |
| `omnivoice-tts-server` | 8950 | TTS OpenAI-compatible front |

## What was changed in `deploy/openai-sdk-voice`

- **Model copied in:** `triton/model_repository/omnivoice_tts/` (config.pbtxt + `1/{model.py,engine.py,duration.py,onnx/}`, ~2.5 GB) and `triton/voices/` (clone prompts).
- **Triton Dockerfile:** swap `onnxruntime` → `onnxruntime-gpu==1.20.1` + add `pydub`.
  - **Safe for ASR:** every ASR `ort.InferenceSession` pins `providers=['CPUExecutionProvider']` and all ASR configs are `KIND_CPU`, so ASR keeps running on CPU unchanged.
- **Triton compose service `triton`:** added GPU reservation, `--load-model=omnivoice_tts`, `stub-timeout-seconds=300`, and the `./triton/voices:/voices` mount.
- Backups saved as `docker-compose.yml.bak.<ts>` and `triton/Dockerfile.bak.<ts>`.

GPU footprint: `omnivoice_tts` uses ~4.2 GB on the L40S (one KIND_GPU instance).
ASR uses no GPU.

## Rust front (separate)

`openai-sdk-tts/docker-compose.serve.yml` runs only `tts-server`, joined to the
shared network, `TRITON_URL=http://triton:8000`, host port 8950. Image
`omnivoice-tts-server:latest`.

```bash
cd openai-sdk-tts
docker compose -f docker-compose.serve.yml up -d
```

## Protocol fix (important)

The Rust client originally base64-encoded the `text`/`params_json` BYTES inputs
(copied from the ASR client, which sends binary audio). The TTS `model.py` reads
them as **raw UTF-8** (it does not base64-decode). Fixed in
`src/client/backend.rs` (`str_input` sends raw strings); the `audio_b64` *output*
is still base64-decoded. Rebuild the rust image after any change here.

## Operate

```bash
# health
curl http://localhost:8950/health
curl http://localhost:8844/v2/models/omnivoice_tts/ready

# synthesize (clone)
curl -X POST http://localhost:8950/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnivoice","voice":"son-tung","input":"Xin chào.","response_format":"wav"}' \
  --output out.wav

# restart just TTS front
docker compose -f docker-compose.serve.yml restart tts-server

# reload Triton (ASR + TTS) — note: brief ASR downtime
cd ../../deploy/openai-sdk-voice && docker compose up -d triton
```

## Add a voice

The shared Triton has no encoder/Whisper. Enroll with the ingest service
(see [../README.md](../README.md)) to produce `<voice>.npy`/`.txt`, then place
them under `deploy/openai-sdk-voice/triton/voices/...`. The serving backend
picks new voices up lazily (no restart).
