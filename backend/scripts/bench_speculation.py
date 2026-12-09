"""Measure what speculative turns save, against a running server.

Plays synthesised speech into /ws in real time (20 ms frames) exactly like the
browser client: speech, then silence, `pause` after 200 ms of quiet and
`speech_end` when the endpoint wait expires. It reports the time from the
endpoint to the transcript / first LLM event, with speculation on and off.

    python -m scripts.bench_speculation            # server on localhost:8000
"""

import argparse
import asyncio
import json
import statistics
import time

import websockets

from app.config import get_settings
from app.voice.tts import EdgeTTS
from scripts.bench_voice import mp3_to_pcm16

PHRASES = [
    "What's the weather like in Mumbai today?",
    "Set a timer for ten minutes.",
    "Open YouTube and play some lo-fi music.",
    "Remind me what my capstone demo date is.",
    "How much battery do I have left?",
]
FRAME = 640  # 20 ms of 16 kHz int16
PAUSE_MS, ENDPOINT_MS = 200, 550


async def run_one(url: str, pcm: bytes, speculate: bool) -> dict:
    async with websockets.connect(url, max_size=None) as ws:
        await ws.recv()  # ready
        await ws.send(json.dumps({"type": "speech_start"}))
        partials = 0
        start = time.perf_counter()
        for i in range(0, len(pcm), FRAME):
            await ws.send(pcm[i : i + FRAME])
            await asyncio.sleep(max(0.0, start + (i // FRAME + 1) * 0.02 - time.perf_counter()))
        silence = b"\0" * FRAME
        for n in range(1, ENDPOINT_MS // 20 + 1):  # the endpoint wait, in real time
            await ws.send(silence)
            if speculate and n * 20 == PAUSE_MS:
                await ws.send(json.dumps({"type": "pause"}))
            await asyncio.sleep(0.02)
        t_end = time.perf_counter()
        await ws.send(json.dumps({"type": "speech_end"}))
        out: dict = {}
        while "llm" not in out:
            m = json.loads(await asyncio.wait_for(ws.recv(), 30))
            dt = (time.perf_counter() - t_end) * 1000
            if m["type"] == "partial":
                partials += 1
            elif m["type"] == "transcript":
                out["transcript_ms"], out["text"] = dt, m["text"]
            elif m["type"] in ("assistant_delta", "error", "turn_end"):
                out["llm"] = m["type"]
                out["llm_ms"] = dt
        out["partials"] = partials
        return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    args = ap.parse_args()
    tts = EdgeTTS(get_settings())
    clips = [mp3_to_pcm16(await tts.synthesize(p)) for p in PHRASES]
    results: dict[bool, list[dict]] = {False: [], True: []}
    for pcm in clips:
        for speculate in (False, True):
            r = await run_one(args.url, pcm, speculate)
            results[speculate].append(r)
            print(
                f"{'spec ' if speculate else 'plain'} endpoint->transcript {r['transcript_ms']:6.0f} ms  "
                f"->{r['llm']:15} {r['llm_ms']:6.0f} ms  partials={r['partials']}  {r['text']!r}"
            )
    for speculate, rs in results.items():
        med = statistics.median(r["transcript_ms"] for r in rs)
        print(f"{'speculative' if speculate else 'baseline   '}: median endpoint->transcript {med:.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
