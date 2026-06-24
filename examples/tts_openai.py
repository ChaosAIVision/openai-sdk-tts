"""Example: drive the OmniVoice TTS server with the OpenAI Python SDK.

    pip install openai
    python examples/tts_openai.py
"""
from pathlib import Path

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8950/v1",
    api_key="sk-no-auth",  # any value if API_KEYS is unset on the server
)

# OpenAI-style helper. response_format="wav" maps to OmniVoice's native 24 kHz
# PCM-16; "mp3"/"opus"/"aac"/"flac"/"pcm" are transcoded server-side.
out = Path("out.wav")
with client.audio.speech.with_streaming_response.create(
    model="omnivoice",            # alias → Triton model "omnivoice_tts"
    voice="son-tung",             # or "male-north-middle"; omit for server default
    input="Xin chào, đây là bản tổng hợp giọng nói nhân bản.",
    response_format="wav",
) as response:
    response.stream_to_file(out)

print(f"wrote {out.resolve()} ({out.stat().st_size} bytes)")


# Plain HTTP equivalent (no SDK):
#
#   curl -X POST http://localhost:8950/v1/audio/speech \
#     -H 'Content-Type: application/json' \
#     -H 'Authorization: Bearer sk-no-auth' \
#     -d '{"model":"omnivoice","voice":"son-tung",
#          "input":"Xin chào","response_format":"wav"}' \
#     --output out.wav
