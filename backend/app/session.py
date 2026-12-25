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
  * Speculation: when the client reports a short pause (~200 ms of quiet), the
    audio so far is transcribed and Claude starts answering *before* the
    end-of-speech wait expires. If the user carries on talking, the guess is
    thrown away; if the endpoint fires with no new speech, the turn is
    committed and its already-streamed tokens are spoken. Local tools never run
    until commit. STT and LLM first-token time overlap the endpoint wait.
  * Live captions: partial transcripts are sent while the user is speaking.
"""

import asyncio
import base64
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from app.agent.agent import Agent, TextDelta, ToolEnd, ToolStart, TurnDone
from app.agent.router import Route
from app.agent.specialists import SPECIALISTS
from app.agent.tools import ToolContext
from app.config import Settings
from app.integrations import Approvals
from app.metrics import (
    FIRST_AUDIO_SECONDS,
    LLM_TTFT_SECONDS,
    PARTIALS,
    ROUTER_SECONDS,
    ROUTES,
    SPECULATION,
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
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000


@dataclass
class Speculation:
    """A turn started at a pause, before the user has provably finished speaking."""

    epoch: int  # speech epoch it belongs to; any new speech invalidates it
    base_len: int  # len(history) when it started
    stt: asyncio.Task  # transcript of the audio up to the pause
    decided: asyncio.Event = field(default_factory=asyncio.Event)  # LLM launched, or decided not to
    gate: asyncio.Event = field(default_factory=asyncio.Event)  # set on commit: tools may run
    text: str | None = None  # the command the LLM is answering (None: no LLM speculation)
    memory_context: str | None = None
    recall_items: list[dict[str, Any]] = field(default_factory=list)
    route: Route | None = None
    history: list[dict[str, Any]] | None = None
    queue: asyncio.Queue | None = None
    runner: asyncio.Task | None = None

    async def cancel(self) -> None:
        for task in (self.runner, self.stt):
            if task and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task


async def _drain(queue: asyncio.Queue) -> AsyncIterator[Any]:
    while (ev := await queue.get()) is not None:
        if isinstance(ev, BaseException):
            raise ev
        yield ev


class VoiceSession:
    def __init__(
        self,
        ws: WebSocket,
        settings: Settings,
        agent: Agent,
        stt: WhisperSTT,
        tts: TTS,
        memory: Any = None,
        router: Any = None,  # app.agent.router.Router
        tasks: Any = None,  # app.agent.background.TaskManager
    ):
        self.ws = ws
        self.router = router
        self.tasks = tasks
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
            tasks=tasks,
        )
        self.wake = WakeGate(settings.assistant_name, settings.wake_aliases)
        self.wake_mode = False
        self.awake_until = 0.0
        self.epoch = 0  # bumps whenever new speech starts or resumes
        self.spec: Speculation | None = None
        self.partial_task: asyncio.Task | None = None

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
        if self.tasks is not None:
            for task in reversed(self.tasks.list()[:20]):  # catch a reconnecting client up, oldest first
                await self.send({"type": "task_update", "task": task})
            self.tasks.subscribe(self._on_task_event)
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if len(self.audio) < MAX_UTTERANCE_BYTES:
                        self.audio.extend(msg["bytes"])
                elif msg.get("text") is not None:
                    try:
                        control = json.loads(msg["text"])
                    except ValueError:
                        control = None
                    if isinstance(control, dict):
                        await self._on_control(control)
                    else:  # one bad frame must not end the conversation
                        log.warning("ignoring malformed control message")
        except WebSocketDisconnect:
            pass
        finally:
            if self.tasks is not None:
                self.tasks.unsubscribe(self._on_task_event)
            await self._drop_spec("cancelled")
            self._stop_partials()
            await self._cancel_turn()
            for t in list(self.ctx.background):
                t.cancel()

    async def _on_control(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "speech_start":
            self.epoch += 1
            await self._drop_spec("cancelled")
            self.audio.clear()
            self._start_partials()
            if self.turn_task and not self.turn_task.done():
                await self._cancel_turn()  # barge-in
                self._open_followup()  # the user is mid-conversation: no wake word needed
                await self.send({"type": "interrupted"})
            await self.send({"type": "state", "state": "listening"})
        elif kind == "pause":
            self._maybe_speculate()
        elif kind == "resume":
            self.epoch += 1  # the user kept talking: the guess is stale
            await self._drop_spec("cancelled")
        elif kind == "speech_end":
            self._stop_partials()
            audio, self.audio = bytes(self.audio), bytearray()
            spec, self.spec = self.spec, None
            if spec is not None and spec.epoch != self.epoch:
                await spec.cancel()
                SPECULATION.labels("cancelled").inc()
                spec = None
            self._start_turn(audio=audio, spec=spec)
        elif kind == "text" and isinstance(msg.get("text"), str) and msg["text"].strip():
            await self._drop_spec("cancelled")
            await self._cancel_turn()
            self._start_turn(text=msg["text"].strip()[:4000])
        elif kind == "interrupt":
            await self._drop_spec("cancelled")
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
            await self._drop_spec("cancelled")
            await self._cancel_turn()
            self.history.clear()
            await self.send({"type": "state", "state": "idle"})

    # ------------------------------------------------------------------ turns
    def _start_turn(
        self, *, audio: bytes | None = None, text: str | None = None, spec: Speculation | None = None
    ) -> None:
        self.turn_id = uuid.uuid4().hex[:8]
        self.turn_task = asyncio.create_task(self._turn(self.turn_id, audio, text, spec))

    # ------------------------------------------------------------------ live captions
    def _start_partials(self) -> None:
        self._stop_partials()
        if self.s.stt_partials:
            self.partial_task = asyncio.create_task(self._partial_loop())

    def _stop_partials(self) -> None:
        if self.partial_task and not self.partial_task.done():
            self.partial_task.cancel()
        self.partial_task = None

    async def _partial_loop(self) -> None:
        step = self.s.partial_interval_ms * BYTES_PER_MS
        sent = 0
        while True:
            await asyncio.sleep(0.12)
            n = len(self.audio)
            if n - sent < step or n < 600 * BYTES_PER_MS or self.spec is not None:
                continue  # not enough new audio, or paused (the speculative pass owns the CPU)
            sent = n
            text = await self.stt.transcribe(bytes(self.audio[:n]))
            if text and self.spec is None:
                PARTIALS.inc()
                await self.send({"type": "partial", "text": text})

    # ------------------------------------------------------------------ speculation
    def _maybe_speculate(self) -> None:
        busy = self.turn_task is not None and not self.turn_task.done()
        if not self.s.speculative or self.spec is not None or busy or len(self.audio) < 300 * BYTES_PER_MS:
            return
        audio = bytes(self.audio)
        spec = Speculation(
            epoch=self.epoch,
            base_len=len(self.history),
            stt=asyncio.create_task(self.stt.transcribe(audio)),
        )
        spec.runner = asyncio.create_task(self._speculate(spec))
        self.spec = spec

    async def _drop_spec(self, outcome: str) -> None:
        spec, self.spec = self.spec, None
        if spec is not None:
            await spec.cancel()
            SPECULATION.labels(outcome).inc()

    async def _speculate(self, spec: Speculation) -> None:
        """Transcribe the audio so far and start the agent on a copy of the history."""
        try:
            text = await spec.stt
            if text and self.wake_mode and not self._awake():
                text = self.wake.strip(text) or ""  # not for us / bare wake word: decided at commit
            if not text:
                return
            spec.route = self._route(text)
            spec.memory_context, spec.recall_items = await self._lookup(text)
            spec.text = text
            spec.history = list(self.history)  # append-only: the copy diverges only by new turns
            spec.queue = asyncio.Queue()
        finally:
            spec.decided.set()
        run = self.agent.run_turn(
            spec.history,
            text,
            self.ctx,
            memory_context=spec.memory_context,
            tool_gate=spec.gate,
            **self._note(spec.route),
        )
        try:
            async with contextlib.aclosing(run) as events:
                async for ev in events:
                    spec.queue.put_nowait(ev)
        except Exception as e:
            spec.queue.put_nowait(e)
        finally:
            spec.queue.put_nowait(None)

    async def _cancel_turn(self) -> None:
        task, self.turn_task = self.turn_task, None
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            TURNS.labels("interrupted").inc()

    async def _turn(
        self, turn_id: str, audio: bytes | None, text: str | None, spec: Speculation | None = None
    ) -> None:
        timer = TurnTimer()
        try:
            if audio is not None:
                await self.send({"type": "state", "state": "thinking"})
                # Speculating: everything after the pause was silence, so the pause transcript is final.
                text = await (spec.stt if spec is not None else self.stt.transcribe(audio))
                STT_SECONDS.observe(timer.mark("stt") / 1000)
                if not text:
                    await self.send({"type": "state", "state": "idle"})
                    return
            assert text is not None
            if audio is not None and self.wake_mode and not self._awake():
                command = self.wake.strip(text)
                if command is None:  # no wake phrase: not for us
                    await self._discard(spec)
                    await self.send({"type": "ignored", "text": text})
                    await self.send({"type": "state", "state": "idle"})
                    return
                if not command:  # just "Hey Nova": acknowledge instantly, no LLM call
                    await self._discard(spec)
                    await self.send({"type": "transcript", "turn_id": turn_id, "text": text})
                    await self._say(turn_id, "Yes?", timer)
                    return
                text = command
            await self.send({"type": "transcript", "turn_id": turn_id, "text": text})
            await self.send({"type": "state", "state": "thinking"})
            await self._respond(turn_id, text, timer, spec)
            self._open_followup()
            await self.send({"type": "wake", "enabled": self.wake_mode, "awake_ms": self._awake_ms()})
            TURNS.labels("ok").inc()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("turn %s failed", turn_id)
            await self._discard(spec)
            TURNS.labels("error").inc()
            self._open_followup()  # the user is engaged; don't make them repeat the wake word
            await self.send({"type": "error", "message": _friendly_error(e)})
            await self.send({"type": "state", "state": "idle"})

    async def _discard(self, spec: Speculation | None) -> None:
        if spec is not None and spec.runner is not None and not spec.gate.is_set():
            await spec.cancel()

    async def _respond(
        self, turn_id: str, text: str, timer: TurnTimer, spec: Speculation | None = None
    ) -> None:
        use: Speculation | None = None
        if spec is not None:
            await spec.decided.wait()
            if spec.queue is not None and spec.text == text and len(self.history) == spec.base_len:
                use = spec
                SPECULATION.labels("hit").inc()
            else:
                await spec.cancel()
                SPECULATION.labels("miss").inc()

        chunker = SentenceChunker()
        clips: asyncio.Queue[asyncio.Task | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speaker(turn_id, clips, timer))

        def speak(sentence: str) -> None:
            clips.put_nowait(asyncio.create_task(self._synth(sentence)))

        if self.ctx.approvals.on_user_turn(text):
            log.info("user confirmed pending action(s)")
        if use is not None:
            assert use.queue is not None and use.history is not None
            timer.mark("recall")
            timer.marks["speculative"] = 1.0
            await self._send_route(turn_id, use.route, timer)
            if use.recall_items:
                await self.send({"type": "recall", "items": use.recall_items})
            self.history = use.history  # adopt the speculative branch
            use.gate.set()  # committed: tools may now run
            source: AsyncIterator[Any] = _drain(use.queue)
        else:
            route = self._route(text)
            await self._send_route(turn_id, route, timer)
            memory_context = await self._recall(text, timer)
            source = self.agent.run_turn(
                self.history, text, self.ctx, memory_context=memory_context, **self._note(route)
            )
        spoke, after_tool = False, False
        try:
            async with contextlib.aclosing(source) as events:
                async for ev in events:
                    if isinstance(ev, TextDelta):
                        if after_tool and spoke and ev.text and not ev.text[0].isspace():
                            ev = TextDelta(" " + ev.text)  # "Let me check." + "Done." are separate blocks
                        spoke, after_tool = spoke or bool(ev.text), after_tool and not ev.text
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
                        after_tool = True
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
                                "preview": ev.preview,
                            }
                        )
                    elif isinstance(ev, TurnDone):
                        timer.mark("llm_done")
            for sentence in chunker.flush():
                speak(sentence)
            clips.put_nowait(None)
            await speaker
        finally:
            if use is not None:
                await use.cancel()  # no-op when finished; closes the agent turn on barge-in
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
        context, items = await self._lookup(text)
        timer.mark("recall")
        if items:
            await self.send({"type": "recall", "items": items})
        return context

    async def _lookup(self, text: str) -> tuple[str | None, list[dict[str, Any]]]:
        if self.memory is None or not len(self.memory):
            return None, []
        hits = await self.memory.search(text, k=self.s.recall_max_items)
        floor = self.s.recall_min_similarity
        # Keyword agreement (BM25) lets a slightly weaker semantic match through.
        hits = [h for h in hits if h.similarity >= floor or (h.lexical and h.similarity >= floor - 0.1)]
        if not hits:
            return None, []
        items = [
            {"id": h.id, "kind": h.kind, "source": h.source, "similarity": round(h.similarity, 2)}
            for h in hits
        ]
        lines = []
        for h in hits:
            label = f"memory #{h.id}" if h.kind == "memory" else f"document {h.source!r}"
            lines.append(f"- [{label}] {h.text[:700]}")
        return "\n".join(lines), items

    # ------------------------------------------------------------------ specialists
    def _route(self, text: str) -> Route | None:
        if self.router is None or not self.s.routing:
            return None
        route = self.router.route(text)
        ROUTER_SECONDS.observe(route.ms / 1000)
        ROUTES.labels(route.agent, route.method).inc()
        return route

    @staticmethod
    def _note(route: Route | None) -> dict[str, Any]:
        return {"agent_note": SPECIALISTS[route.agent].instructions} if route else {}

    async def _send_route(self, turn_id: str, route: Route | None, timer: TurnTimer) -> None:
        if route is None:
            return
        timer.marks["route_ms"] = route.ms
        spec = SPECIALISTS[route.agent]
        await self.send(
            {
                "type": "route",
                "turn_id": turn_id,
                "agent": route.agent,
                "label": spec.label,
                "icon": spec.icon,
                "confidence": route.confidence,
                "method": route.method,
                "ms": route.ms,
            }
        )

    # ------------------------------------------------------------------ notifications
    async def _announce(self, sentence: str, kind: str) -> None:
        await self.send({"type": "notification", "text": sentence})
        mp3 = await self.tts.synthesize(sentence)
        await self.send(
            {
                "type": "audio",
                "turn_id": f"{kind}-{uuid.uuid4().hex[:6]}",
                "seq": 0,
                "text": sentence,
                "data": base64.b64encode(mp3).decode(),
            }
        )

    async def _on_tool_notify(self, event: dict[str, Any]) -> None:
        if event.get("type") == "timer_done":
            label = event.get("label", "your")
            await self._announce(f"Heads up: your {label} timer is done.", "timer")

    async def _on_task_event(self, event: dict[str, Any]) -> None:
        await self.send(event)
        task = event["task"]
        if task["status"] not in ("done", "error"):
            return
        # Don't talk over the user or over a reply in progress: wait (up to a minute) for a quiet moment.
        for _ in range(200):
            if (self.turn_task is None or self.turn_task.done()) and not self.audio:
                break
            await asyncio.sleep(0.3)
        what = "research" if task["agent"] == "research" else "coding task"
        if task["status"] == "done":
            sentence = f"Your {what} is ready. {task['summary'] or ''}".strip()
        else:
            sentence = f"Sorry, your background {what} failed."
        await self._announce(sentence, "task")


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
