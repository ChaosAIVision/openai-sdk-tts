#!/usr/bin/env bash
# Populate ./models with the bundled ONNX weights so the stack runs offline and
# `docker compose down`/`up` never re-downloads from Hugging Face.
#
#   ./download_models.sh
#
# Requires the `huggingface_hub` CLI (`pip install huggingface_hub`). Honors
# HF_ENDPOINT (e.g. export HF_ENDPOINT=https://hf-mirror.com) for mirrors.
set -euo pipefail

GEN_REPO="${ONNX_MODEL_REPO:-ChaosAIVision/omni-onnx-finetunned-vn-en}"
ENC_REPO="${ONNX_ENCODER_REPO:-gluschenko/higgs-audio-v2-tokenizer-onnx}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
# Generator ships inside the Triton model repository; encoder is for ingest.
GEN_DIR="$ROOT/triton/model_repository/omnivoice_tts/1/onnx"
ENC_DIR="$ROOT/models/encoder"

dl() {  # repo, dest, patterns...
  local repo="$1"; local dest="$2"; shift 2
  mkdir -p "$dest"
  echo ">> $repo -> $dest"
  hf download "$repo" "$@" --local-dir "$dest" >/dev/null
}

# Generator: step + decoder + tokenizer + manifest (skip the JS/web extras).
dl "$GEN_REPO" "$GEN_DIR" \
  manifest.json omnivoice_step.onnx omnivoice_step.data audio_decoder.onnx \
  'tokenizer/*'

# Encoder: only the encoder graph (skip the decoder we don't use).
dl "$ENC_REPO" "$ENC_DIR" \
  'onnx/higgs_audio_v2_tokenizer_encoder.onnx' config.json preprocessor_config.json

echo "done. models/ is $(du -sh "$ROOT/models" | cut -f1)"
