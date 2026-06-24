#!/usr/bin/env python3
"""Synthesize speech in the cloned Sơn Tùng voice from the deployed TTS server.

Pure stdlib (no pip install needed). Talks to the OpenAI-compatible endpoint
`POST /v1/audio/speech` on the running tts-server (default http://localhost:8950).

    python examples/clone_son_tung.py
    python examples/clone_son_tung.py "Câu của riêng bạn" out.wav
    BASE_URL=http://localhost:8950 API_KEY=sk-xxx python examples/clone_son_tung.py
"""
import json
import os
import sys
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8950").rstrip("/")
API_KEY = os.environ.get("API_KEY", "")           # only needed if the server sets API_KEYS
VOICE = os.environ.get("VOICE", "son-tung")        # or the slug "male-north-middle"


def speak(text: str, out_path: str, response_format: str = "wav") -> None:
    payload = json.dumps({
        "model": "omnivoice",            # alias -> Triton model "omnivoice_tts"
        "voice": VOICE,
        "input": text,
        "response_format": response_format,
        # optional extras: "speed": 1.0, "language": "vi", "num_step": 32
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{BASE_URL}/v1/audio/speech",
        data=payload,
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {API_KEY}"} if API_KEY else {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        audio = resp.read()
        ctype = resp.headers.get("Content-Type", "?")
    with open(out_path, "wb") as f:
        f.write(audio)
    print(f"[{VOICE}] {len(audio):>7} bytes  {ctype:10}  '{text}'  -> {out_path}")


def main() -> None:
    if len(sys.argv) > 1:
        speak(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "son_tung.wav")
        return
    samples = [
        ("Xin chào bạn, tôi là Trường.", "son_tung_1.wav"),
        ("Hôm nay trời đẹp, chúc bạn một ngày tốt lành.", "son_tung_2.wav"),
        ("Đây là giọng nói được nhân bản bằng OmniVoice.", "son_tung_3.wav"),
    ]
    for text, out in samples:
        speak(text, out)


if __name__ == "__main__":
    main()
