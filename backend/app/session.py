"""One WebSocket voice session: audio in -> STT -> agent -> sentence TTS -> audio out.

Latency strategy
  * The client streams 16 kHz PCM *while* the user speaks and signals end of
    speech, so STT starts the instant they stop.
  * LLM text is cut into sentences as it streams; each sentence's TTS starts
    immediately and runs concurrently with generation of the next one.
  * Audio clips are sent in order as soon as each is ready (gapless playback
    on the client).
  * Barge-in: when the user starts talking over the assistant, the in-flight
    turn (LLM stream, tools, TTS) is cancelled at once.
"""

import asyncio
import base64
import contextlib
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from app.agent.agent import Agent, TextDelta, ToolEnd, ToolStart, TurnDone
from app.agent.tools import ToolContext
from app.config import Settings
from app.integrations import Approvals
from app.metrics import (
    FIRST_AUDIO_SECONDS,
    LLM_TTFT_SECONDS,
    STT_SECONDS,
    TTS_FIRST_SECONDS,
    TURNS,
    TurnTimer,
)
from app.voice.chunker import SentenceChunker
from app.voice.stt import SAMPLE_RATE, WhisperSTT
from app.voice.tts import TTS
from app.voice.wake import WakeGate

log = logging.getLogger(__name__)

MAX_UTTERANCE_BYTES = SAMPLE_RATE * 2 * 30  # 30 s of 16-bit audio
TTS_CONCURRENCY = 3


class VoiceSession:
    def __init__(
        self,
        ws: WebSocket,
        settings: Settings,
        agent: Agent,
        stt: WhisperSTT,
        tts: TTS,
        memory: Any = None,
    ):
        self.ws = ws
        self.s = settings
        self.agent = agent
        self.stt = stt
        self.tts = tts
        self.history: list[dict[str, Any]] = []
        self.audio = bytearray()
        self.turn_task: asyncio.Task | None = None
        self.turn_id: str | None = None
        self._send_lock = asyncio.Lock()
        self._tts_sem = asyncio.Semaphore(TTS_CONCURRENCY)
        self.memory = memory
        self.ctx = ToolContext(
            data_dir=Path(settings.data_dir),
            notify=self._on_tool_notify,
            memory=memory,
            approvals=Approvals(),
        )
        self.wake = WakeGate(settings.assistant_name, settings.wake_aliases)
        self.wake_mode = False
        self.awake_until = 0.0

    # ------------------------------------------------------------------ I/O
    async def send(self, msg: dict[str, Any]) -> None:
        async with self._send_lock:
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):
                await self.ws.send_text(json.dumps(msg))

    async def run(self) -> None:
        await self.send(
            {
                "type": "ready",
                "assistant": self.s.assistant_name,
                "model": self.s.llm_model,
                "stt_model": self.s.stt_model,
                "voice": self.tts.name,
                "sample_rate": SAMPLE_RATE,
            }
        )
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if len(self.audio) < MAX_UTTERANCE_BYTES:
                        self.audio.extend(msg["bytes"])
                elif msg.get("text") is not None:
                    await self._on_control(json.loads(msg["text"]))
        except WebSocketDisconnect:
            pass
        finally:
            await self._cancel_turn()
            for t in list(self.ctx.background):
                t.cancel()

    async def _on_control(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "speech_start":
            self.audio.clear()
            if self.turn_task and not self.turn_task.done():
                await self._cancel_turn()  # barge-in
                self._open_followup()  # the user is mid-conversation: no wake word needed
                await self.send({"type": "interrupted"})
            await self.send({"type": "state", "state": "listening"})
        elif kind == "speech_end":
            audio, self.audio = bytes(self.audio), bytearray()
            self._start_turn(audio=audio)
        elif kind == "text" and str(msg.get("text", "")).strip():
            await self._cancel_turn()
            self._start_turn(text=str(msg["text"]).strip()[:4000])
        elif kind == "interrupt":
            await self._cancel_turn()
            await self.send({"type": "interrupted"})
            await self.send({"type": "state", "state": "idle"})
        elif kind == "config":
            self.wake_mode = bool(msg.get("wake_word", self.wake_mode))
            await self.send({"type": "wake", "enabled": self.wake_mode, "awake_ms": self._awake_ms()})
        elif kind == "playback_done":
            if time.monotonic() < self.awake_until:  # follow-up window counts from when audio ends
                self._open_followup()
                await self.send({"type": "wake", "enabled": self.wake_mode, "awake_ms": self._awake_ms()})
        elif kind == "reset":
            await self._cancel_turn()
            self.history.clear()
            await self.send({"type": "state", "state": "idle"})

    # ------------------------------------------------------------------ turns
    def _start_turn(self, *, audio: bytes | None = None, text: str | None = None) -> None:
        self.turn_id = uuid.uuid4().hex[:8]
        self.turn_task = asyncio.create_task(self._turn(self.turn_id, audio, text))

    async def _cancel_turn(self) -> None:
        task, self.turn_task = self.turn_task, None
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            TURNS.labels("interrupted").inc()

    async def _turn(self, turn_id: str, audio: bytes | None, text: str | None) -> None:
        timer = TurnTimer()
        try:
            if audio is not None:
                await self.send({"type": "state", "state": "thinking"})
                text = await self.stt.transcribe(audio)
                STT_SECONDS.observe(timer.mark("stt") / 1000)
                if not text:
                    await self.send({"type": "state", "state": "idle"})
                    return
            assert text is not None
            if audio is not None and self.wake_mode and not self._awake():
                command = self.wake.strip(text)
                if command is None:  # no wake phrase: not for us
                    await self.send({"type": "ignored", "text": text})
                    await self.send({"type": "state", "state": "idle"})
                    return
                if not command:  # just "Hey Nova": acknowledge instantly, no LLM call
                    await self.send({"type": "transcript", "turn_id": turn_id, "text": text})
                    await self._say(turn_id, "Yes?", timer)
                    return
                text = command
            await self.send({"type": "transcript", "turn_id": turn_id, "text": text})
            await self.send({"type": "state", "state": "thinking"})
            await self._respond(turn_id, text, timer)
            self._open_followup()
            await self.send({"type": "wake", "enabled": self.wake_mode, "awake_ms": self._awake_ms()})
            TURNS.labels("ok").inc()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("turn %s failed", turn_id)
            TURNS.labels("error").inc()
            self._open_followup()  # the user is engaged; don't make them repeat the wake word
            await self.send({"type": "error", "message": _friendly_error(e)})
            await self.send({"type": "state", "state": "idle"})

    async def _respond(self, turn_id: str, text: str, timer: TurnTimer) -> None:
        chunker = SentenceChunker()
        clips: asyncio.Queue[asyncio.Task | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speaker(turn_id, clips, timer))

        def speak(sentence: str) -> None:
            clips.put_nowait(asyncio.create_task(self._synth(sentence)))

        if self.ctx.approvals.on_user_turn(text):
            log.info("user confirmed pending action(s)")
        memory_context = await self._recall(text, timer)
        try:
            run = self.agent.run_turn(self.history, text, self.ctx, memory_context=memory_context)
            async with contextlib.aclosing(run) as events:
                async for ev in events:
                    if isinstance(ev, TextDelta):
                        if "llm_first_token" not in timer.marks:
                            LLM_TTFT_SECONDS.observe(timer.since("recall") / 1000)
                            timer.mark("llm_first_token")
                        await self.send({"type": "assistant_delta", "turn_id": turn_id, "text": ev.text})
                        for sentence in chunker.feed(ev.text):
                            speak(sentence)
                    elif isinstance(ev, ToolStart):
                        # Finish the sentence before the tool call so it is spoken right away.
                        for sentence in chunker.flush():
                            speak(sentence)
                        timer.mark(f"tool:{ev.name}")
                        await self.send(
                            {
                                "type": "tool",
                                "phase": "start",
                                "turn_id": turn_id,
                                "id": ev.id,
                                "name": ev.name,
                                "input": ev.input,
                            }
                        )
                    elif isinstance(ev, ToolEnd):
                        await self.send(
                            {
                                "type": "tool",
                                "phase": "end",
                                "turn_id": turn_id,
                                "id": ev.id,
                                "name": ev.name,
                                "result": ev.result[:500],
                                "is_error": ev.is_error,
                            }
                        )
                    elif isinstance(ev, TurnDone):
                        timer.mark("llm_done")
            for sentence in chunker.flush():
                speak(sentence)
            clips.put_nowait(None)
            await speaker
        finally:
            if not speaker.done():
                speaker.cancel()
            while not clips.empty():
                pending = clips.get_nowait()
                if pending:
                    pending.cancel()

        await self.send({"type": "turn_end", "turn_id": turn_id, "metrics": timer.summary()})

    async def _synth(self, sentence: str) -> tuple[str, bytes]:
        async with self._tts_sem:
            return sentence, await self.tts.synthesize(sentence)

    async def _speaker(self, turn_id: str, clips: asyncio.Queue, timer: TurnTimer) -> None:
        """Send clips strictly in order, each as soon as it (and its predecessors) are ready."""
        seq = 0
        while (task := await clips.get()) is not None:
            sentence, mp3 = await task
            if not mp3:
                continue
            if seq == 0:
                first = timer.mark("first_audio")
                FIRST_AUDIO_SECONDS.observe(first / 1000)
                TTS_FIRST_SECONDS.observe((first - timer.marks.get("llm_first_token", 0)) / 1000)
                await self.send({"type": "state", "state": "speaking"})
            await self.send(
                {
                    "type": "audio",
                    "turn_id": turn_id,
                    "seq": seq,
                    "text": sentence,
                    "data": base64.b64encode(mp3).decode(),
                }
            )
            seq += 1

    # ------------------------------------------------------------------ wake word
    def _awake(self) -> bool:
        return time.monotonic() < self.awake_until

    def _awake_ms(self) -> int:
        return max(0, round((self.awake_until - time.monotonic()) * 1000))

    def _open_followup(self) -> None:
        self.awake_until = time.monotonic() + self.s.followup_seconds

    async def _say(self, turn_id: str, sentence: str, timer: TurnTimer) -> None:
        """Speak a fixed phrase without calling the LLM (e.g. 'Yes?' after a bare wake word)."""
        await self.send({"type": "assistant_delta", "turn_id": turn_id, "text": sentence})
        clip = await self.tts.synthesize(sentence)
        timer.mark("first_audio")
        await self.send({"type": "state", "state": "speaking"})
        await self.send(
            {"type": "audio", "turn_id": turn_id, "seq": 0, "text": sentence,
             "data": base64.b64encode(clip).decode()}
        )  # fmt: skip
        self._open_followup()
        await self.send({"type": "wake", "enabled": self.wake_mode, "awake_ms": self._awake_ms()})
        await self.send({"type": "turn_end", "turn_id": turn_id, "metrics": timer.summary()})

    # ------------------------------------------------------------------ memory
    async def _recall(self, text: str, timer: TurnTimer) -> str | None:
        """Attach the most relevant memories / document excerpts to the user turn (~5-15 ms)."""
        if self.memory is None or not len(self.memory):
            timer.mark("recall")
            return None
        hits = await self.memory.search(text, k=self.s.recall_max_items)
        timer.mark("recall")
        floor = self.s.recall_min_similarity
        # Keyword agreement (BM25) lets a slightly weaker semantic match through.
        hits = [h for h in hits if h.similarity >= floor or (h.lexical and h.similarity >= floor - 0.1)]
        if not hits:
            return None
        await self.send(
            {"type": "recall", "items": [{"id": h.id, "kind": h.kind, "source": h.source,
                                          "similarity": round(h.similarity, 2)} for h in hits]}
        )  # fmt: skip
        lines = []
        for h in hits:
            label = f"memory #{h.id}" if h.kind == "memory" else f"document {h.source!r}"
            lines.append(f"- [{label}] {h.text[:700]}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ tool callbacks
    async def _on_tool_notify(self, event: dict[str, Any]) -> None:
        if event.get("type") == "timer_done":
            label = event.get("label", "your")
            sentence = f"Heads up: your {label} timer is done."
            await self.send({"type": "notification", "text": sentence})
            mp3 = await self.tts.synthesize(sentence)
            await self.send(
                {
                    "type": "audio",
                    "turn_id": f"timer-{uuid.uuid4().hex[:6]}",
                    "seq": 0,
                    "text": sentence,
                    "data": base64.b64encode(mp3).decode(),
                }
            )


def _friendly_error(e: Exception) -> str:
    import anthropic

    if isinstance(e, anthropic.AuthenticationError) or "authentication method" in str(e):
        return "Claude API credentials are missing or invalid. Set ANTHROPIC_API_KEY in .env."
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limited by the Claude API. Try again in a moment."
    if isinstance(e, anthropic.APIConnectionError):
        return "Couldn't reach the Claude API. Check your internet connection."
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API error ({e.status_code})."
    return f"{type(e).__name__}: {e}"
