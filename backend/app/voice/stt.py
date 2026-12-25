"""Local speech-to-text with faster-whisper (CTranslate2).

Tuned for latency: greedy decoding (beam_size=1), no timestamps, no
conditioning on previous text, and the model is warmed up at startup so the
first real request doesn't pay for lazy initialisation.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from app.config import Settings

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


class WhisperSTT:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self.device = "unloaded"
        # Two workers: a live-caption (partial) pass must never queue in front of the
        # speculative / final pass that the user is actually waiting for.
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stt")

    def load(self) -> None:
        from faster_whisper import WhisperModel

        s = self.settings
        device = s.stt_device
        compute_type = s.stt_compute_type
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"
        if device == "cpu" and "float16" in compute_type:
            compute_type = "int8"
        log.info("Loading Whisper model=%s device=%s compute=%s", s.stt_model, device, compute_type)
        try:
            self._model = WhisperModel(s.stt_model, device=device, compute_type=compute_type, num_workers=2)
            self._warm_up()  # CUDA libs (cuBLAS/cuDNN) are only loaded on first inference
        except Exception as e:
            if device == "cpu":
                raise
            log.warning("GPU unavailable (%s); falling back to CPU int8", e)
            device = "cpu"
            self._model = WhisperModel(s.stt_model, device="cpu", compute_type="int8", num_workers=2)
            self._warm_up()
        self.device = device
        log.info("Whisper ready on %s", device)

    def _warm_up(self) -> None:
        self._transcribe_sync(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

    @property
    def ready(self) -> bool:
        return self._model is not None

    async def transcribe(self, pcm16: bytes) -> str:
        """Transcribe little-endian int16 mono PCM at 16 kHz."""
        pcm16 = pcm16[: len(pcm16) & ~1]  # a cut-off frame can leave half a sample at the end
        audio = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size < SAMPLE_RATE * 0.2:  # < 200 ms: almost certainly noise
            return ""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, self._transcribe_sync, audio)

    def _transcribe_sync(self, audio: np.ndarray) -> str:
        assert self._model is not None, "call load() first"
        segments, _ = self._model.transcribe(
            audio,
            language=self.settings.stt_language,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,  # endpointing already happens client-side
            hotwords=f"Hey {self.settings.assistant_name}",  # bias decoding toward the wake phrase
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return _drop_hallucinations(text)


# Whisper produces these on silence / noise.
_HALLUCINATIONS = {"", "you", "thank you.", "thanks for watching!", "thank you for watching.", "bye.", "."}


def _drop_hallucinations(text: str) -> str:
    return "" if text.lower() in _HALLUCINATIONS else text


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False
