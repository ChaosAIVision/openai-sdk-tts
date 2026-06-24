# openai-sdk-tts — Documentation

Status notes and decision records for the OmniVoice ONNX TTS stack. The
top-level [`../README.md`](../README.md) is the user-facing setup guide; these
docs explain **why** the system is built the way it is.

> Last updated: 2026-06-24. This is a living document — extend as the system evolves.

## Index

- [architecture.md](architecture.md) — what runs, which models, how cloning works,
  and the two non-obvious fixes that make it sound right.
- [batching.md](batching.md) — the dynamic-batching investigation: why it does
  **not** work with the current ONNX exports, the evidence, and the options.

## One-paragraph status

The stack serves OmniVoice text-to-speech, **torch-free**, on ONNX Runtime behind
an OpenAI-compatible Rust front (`POST /v1/audio/speech`). The generator is the
**Vietnamese-finetuned** export `ChaosAIVision/omni-onnx-finetunned-vn-en`
(a.k.a. `tritueviet/omni-onnx-finetunned-vn-en`). Voice cloning works and is
validated. Decoding is **single-item** (one request per forward); **dynamic
batching is not available** because the ONNX export loses OmniVoice's
FlexAttention masking (padding leaks) — see [batching.md](batching.md). Throughput
scales with `instance_group count` (parallel instances), not batching.

## Key decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Engine | ONNX Runtime, torch-free serving | No PyTorch in the serving container |
| Generator model | `ChaosAIVision/omni-onnx-finetunned-vn-en` (VN) | Best Vietnamese quality (finetuned) |
| Clone encoder | `gluschenko/higgs-audio-v2-tokenizer-onnx` | Provides the missing audio encoder |
| Ref transcript | faster-whisper (in `ingest` only) | Required for clone alignment; torch-free |
| Decode sampling | greedy (default) | Gumbel sampling garbled audio |
| Throughput | `instance_group count` (concurrency) | ONNX exports can't be batched (padding) |
| Rejected | `gluschenko/omnivoice-onnx` (base) | Base (weaker VN) and also can't batch |
| Deferred | TensorRT-LLM | Not installed; not torch-free; heavier |
