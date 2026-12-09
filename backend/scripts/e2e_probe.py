"""End-to-end probe against a running server: speaks a phrase over the WebSocket
exactly like the browser does and prints every event with its timestamp.

    python -m scripts.e2e_probe "open youtube"          # server on :8000
"""

import asyncio
import json
import sys
import time

import websockets

from app.config import get_settings
from app.voice.tts import EdgeTTS
from scripts.bench_voice import mp3_to_pcm16

FRAME_BYTES = 640  # 20 ms of 16 kHz int16


async def main(phrase: str, url: str = "ws://127.0.0.1:8000/ws") -> None:
    pcm = mp3_to_pcm16(await EdgeTTS(get_settings()).synthesize(phrase))
    async with websockets.connect(url, max_size=None) as ws:
        print("ready:", json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "speech_start"}))
        for i in range(0, len(pcm), FRAME_BYTES):
            await ws.send(pcm[i : i + FRAME_BYTES])
        t0 = time.perf_counter()
        await ws.send(json.dumps({"type": "speech_end"}))
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
            dt = (time.perf_counter() - t0) * 1000
            if m["type"] == "audio":
                m = {**m, "data": f"<{len(m['data'])} b64 chars>"}
            print(f"{dt:7.0f} ms  {json.dumps(m)[:160]}")
            if m["type"] in ("turn_end", "error"):
                break


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "What time is it right now?"))
