"""Voice-ingest service (torch-free).

Separate from the serving stack: this is where the heavy, one-off voice
enrollment lives — the Higgs audio **encoder** (waveform → 8-codebook codes) and
**faster-whisper** (reference transcript). It writes the two artifacts the Triton
serving backend consumes:

  <voices>/<gender>/<region>/<age>/<voice>.npy   audio codes [8, T] (int64)
  <voices>/<gender>/<region>/<age>/<voice>.txt   reference transcript

Run on demand (compose profile `ingest`); the serving stack never imports
Whisper or the encoder. POST a clip → artifacts land in the shared voices volume
→ the serving backend picks the new voice up lazily (no restart).
"""

import os
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

VOICES_DIR = os.environ.get("VOICES_DIR", "/voices")
ENCODER_REPO = os.environ.get("ONNX_ENCODER_REPO", "gluschenko/higgs-audio-v2-tokenizer-onnx")
ENCODER_DIR = os.environ.get("ONNX_ENCODER_DIR", "").strip()
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "vi")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")
SAMPLE_RATE = 24000
CHUNK = SAMPLE_RATE  # encoder input is fixed at 1 second
_AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus")

app = FastAPI(title="omnivoice-tts ingest", version="0.1.0")
_state = {"encoder": None, "whisper": None}


def _encoder():
    if _state["encoder"] is None:
        path = _resolve_encoder_path()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        _state["encoder"] = ort.InferenceSession(path, providers=providers)
    return _state["encoder"]


def _resolve_encoder_path():
    rel = os.path.join("onnx", "higgs_audio_v2_tokenizer_encoder.onnx")
    if ENCODER_DIR and os.path.isfile(os.path.join(ENCODER_DIR, rel)):
        return os.path.join(ENCODER_DIR, rel)
    from huggingface_hub import snapshot_download

    base = snapshot_download(repo_id=ENCODER_REPO)
    return os.path.join(base, rel)


def _whisper():
    if _state["whisper"] is None:
        from faster_whisper import WhisperModel

        _state["whisper"] = WhisperModel(
            WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE
        )
    return _state["whisper"]


def _load_audio_24k(path):
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def _encode(waveform):
    sess = _encoder()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    parts = []
    for s in range(0, max(len(wav), 1), CHUNK):
        seg = wav[s:s + CHUNK]
        if len(seg) < CHUNK:
            seg = np.pad(seg, (0, CHUNK - len(seg)))
        out = sess.run([out_name], {in_name: seg[None, None].astype(np.float32)})[0]
        parts.append(np.asarray(out[0], dtype=np.int64))
    return np.concatenate(parts, axis=1)


def _transcribe(path):
    segments, info = _whisper().transcribe(path, language=WHISPER_LANGUAGE)
    text = " ".join(s.text for s in segments).strip()
    return text, info.language


def _safe_name(name):
    cleaned = "".join(c for c in name if c.isalnum() or c in "-_").strip("-_")
    if not cleaned:
        raise HTTPException(status_code=400, detail="invalid voice id")
    return cleaned


@app.get("/health")
def health():
    return {"status": "ok", "voices_dir": VOICES_DIR, "whisper": WHISPER_MODEL}


@app.get("/voices")
def list_voices():
    out = []
    for root, _d, files in os.walk(VOICES_DIR):
        for fn in files:
            stem, ext = os.path.splitext(fn)
            if ext.lower() != ".npy":
                continue
            txt = os.path.join(root, stem + ".txt")
            out.append({
                "voice": stem,
                "path": os.path.relpath(os.path.join(root, fn), VOICES_DIR),
                "has_ref_text": os.path.isfile(txt),
            })
    return {"voices": out}


@app.post("/voices")
async def ingest_voice(
    file: UploadFile,
    voice: str = Form(...),
    gender: str = Form(""),
    region: str = Form(""),
    age: str = Form(""),
    ref_text: str = Form(""),
    language: str = Form(""),
):
    voice = _safe_name(voice)
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext and ext not in _AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"unsupported audio type {ext}")

    dest_dir = os.path.join(VOICES_DIR, *[p for p in (gender, region, age) if p])
    os.makedirs(dest_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=ext or ".bin", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        wav = _load_audio_24k(tmp_path)
        if wav.size < CHUNK // 4:
            raise HTTPException(status_code=400, detail="reference clip too short")
        codes = _encode(wav)
        text = ref_text.strip()
        detected = None
        if not text:
            if language:
                global WHISPER_LANGUAGE  # allow per-request override
                WHISPER_LANGUAGE = language
            text, detected = _transcribe(tmp_path)
    finally:
        os.unlink(tmp_path)

    npy = os.path.join(dest_dir, f"{voice}.npy")
    txt = os.path.join(dest_dir, f"{voice}.txt")
    np.save(npy, codes.astype(np.int64))
    with open(txt, "w", encoding="utf-8") as f:
        f.write(text or "")

    return JSONResponse({
        "voice": voice,
        "path": os.path.relpath(npy, VOICES_DIR),
        "codes_shape": list(codes.shape),
        "frames": int(codes.shape[-1]),
        "duration_sec": round(wav.size / SAMPLE_RATE, 2),
        "ref_text": text,
        "ref_text_language": detected,
        "ref_text_source": "provided" if ref_text.strip() else "whisper",
    })


@app.delete("/voices/{voice}")
def delete_voice(voice: str):
    voice = _safe_name(voice)
    removed = []
    for root, _d, files in os.walk(VOICES_DIR):
        for fn in files:
            stem, ext = os.path.splitext(fn)
            if stem == voice and ext.lower() in (".npy", ".txt"):
                os.remove(os.path.join(root, fn))
                removed.append(os.path.relpath(os.path.join(root, fn), VOICES_DIR))
    if not removed:
        raise HTTPException(status_code=404, detail=f"voice '{voice}' not found")
    return {"deleted": removed}
