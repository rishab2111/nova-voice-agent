"""Text-to-speech providers.

* KokoroTTS (default): Kokoro-82M running locally on ONNX Runtime. No network
  round-trip, ~0.3-0.7 s per sentence on a laptop CPU.
* EdgeTTS (fallback): Microsoft neural voices over the network; zero setup
  but 1.5-2 s before the first byte.

Both return a self-contained audio clip (WAV or MP3) that the browser decodes
with decodeAudioData and schedules gaplessly.
"""

import asyncio
import io
import logging
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np

from app.config import Settings

log = logging.getLogger(__name__)


class TTS(Protocol):
    name: str

    async def synthesize(self, text: str) -> bytes: ...


class EdgeTTS:
    name = "edge-tts"

    def __init__(self, settings: Settings):
        self.voice = settings.tts_voice
        self.rate = settings.tts_rate

    def load(self) -> None:
        pass

    async def synthesize(self, text: str) -> bytes:
        import edge_tts

        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate)
        parts = [c["data"] async for c in communicate.stream() if c["type"] == "audio"]
        return b"".join(parts)


class KokoroTTS:
    name = "kokoro"

    def __init__(self, settings: Settings):
        self.s = settings
        self._k = None
        # Serialise inference: ONNX Runtime already uses every core per call.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    def load(self) -> None:
        import espeakng_loader

        # The bundled espeak-ng library has a build-machine data path baked in.
        os.environ.setdefault("ESPEAK_DATA_PATH", espeakng_loader.get_data_path())
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        opts = ort.SessionOptions()
        # Don't busy-wait between inferences: spinning threads steal CPU from Whisper.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            self.s.kokoro_model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._k = Kokoro.from_session(session, self.s.kokoro_voices_path)
        self._create("Warm up.")  # first inference allocates buffers

    async def synthesize(self, text: str) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, self._create, text)

    def _create(self, text: str) -> bytes:
        assert self._k is not None, "call load() first"
        samples, sr = self._k.create(text, voice=self.s.kokoro_voice, speed=self.s.kokoro_speed, lang="en-us")
        return to_wav(samples, sr)


def to_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def create_tts(settings: Settings) -> TTS:
    """Pick the configured provider; fall back to edge-tts if Kokoro can't load."""
    if settings.tts_provider == "kokoro":
        if Path(settings.kokoro_model_path).exists() and Path(settings.kokoro_voices_path).exists():
            tts = KokoroTTS(settings)
            try:
                tts.load()
                log.info("TTS: Kokoro (local) voice=%s", settings.kokoro_voice)
                return tts
            except Exception:
                log.warning("Kokoro failed to load; falling back to edge-tts", exc_info=True)
        else:
            log.warning("Kokoro model files missing (run: python -m scripts.download_models); using edge-tts")
    log.info("TTS: edge-tts voice=%s", settings.tts_voice)
    return EdgeTTS(settings)
