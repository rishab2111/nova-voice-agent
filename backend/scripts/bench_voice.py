"""Benchmark the voice stages (STT and TTS) in isolation.

Synthesises test utterances with the TTS voice, decodes them to 16 kHz PCM,
then times Whisper transcription and first-sentence TTS over several runs.

    python -m scripts.bench_voice            # from backend/
"""

import asyncio
import io
import statistics
import time

import av

from app.config import get_settings
from app.voice.stt import WhisperSTT
from app.voice.tts import EdgeTTS, create_tts

PHRASES = [
    "What's the weather like in Delhi today?",
    "Open YouTube and play some lo-fi music.",
    "Set a timer for five minutes for my tea.",
    "How much battery do I have left?",
    "Remind me what I told you about my project yesterday.",
]


def mp3_to_pcm16(mp3: bytes) -> bytes:
    container = av.open(io.BytesIO(mp3))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    for frame in container.decode(audio=0):
        for out in resampler.resample(frame):
            chunks.append(out.to_ndarray().tobytes())
    return b"".join(chunks)


def p(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


async def main() -> None:
    s = get_settings()
    stt, voice_gen = WhisperSTT(s), EdgeTTS(s)
    stt.load()
    tts = create_tts(s)

    tts_ms, stt_ms, results = [], [], []
    for phrase in PHRASES:
        t0 = time.perf_counter()
        await tts.synthesize(phrase)
        tts_ms.append((time.perf_counter() - t0) * 1000)
        mp3 = await voice_gen.synthesize(phrase)  # test input: a different voice
        pcm = mp3_to_pcm16(mp3)
        audio_s = len(pcm) / 2 / 16000
        t0 = time.perf_counter()
        text = await stt.transcribe(pcm)
        stt_ms.append((time.perf_counter() - t0) * 1000)
        results.append((phrase, text, audio_s))

    print(f"\nWhisper '{s.stt_model}' on {stt.device} | TTS {tts.name}\n")
    for (_, text, dur), ms in zip(results, stt_ms, strict=True):
        print(f"  {dur:4.1f}s audio  STT {ms:6.0f} ms  '{text}'")
    for name, vals in (("STT", stt_ms), ("TTS (one sentence)", tts_ms)):
        print(f"{name:>20}: p50 {statistics.median(vals):6.0f} ms   p90 {p(vals, 0.9):6.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
