# Triton Inference Server — serving only (torch-free, light).
#
# Serves ChaosAIVision/omni-onnx-finetunned-vn-en (step.onnx + audio_decoder.onnx
# + Qwen2 tokenizer) via a Python backend that drives ONNX Runtime with NumPy.
# No PyTorch, no audio encoder, no Whisper here — voice-clone prompts (.npy/.txt)
# are produced by the separate `ingest` service and read from /voices.
#
# Build context is this triton/ dir (self-contained).
FROM nvcr.io/nvidia/tritonserver:25.01-py3

# ffmpeg is needed by pydub for mp3/opus/aac output encoding.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# GPU ONNX Runtime + a torch-free tokenizer stack. The engine falls back to the
# CPU execution provider automatically if CUDA EP is unavailable at runtime.
RUN pip install --no-cache-dir \
    "onnxruntime-gpu==1.20.1" \
    "transformers==4.46.3" \
    "tokenizers>=0.20" \
    "huggingface_hub>=0.25" \
    "numpy<2" \
    soundfile \
    pydub

# model_repository (with engine.py/model.py/duration.py) and voices/ are
# bind-mounted at runtime; ONNX weights download to the HF cache on first start.
EXPOSE 8000 8001 8002
