"""Background sub-agents: long research / coding jobs that don't block the voice loop.

The voice agent hands a self-contained task to `delegate_task` and keeps
talking. The sub-agent is a separate Claude conversation with its own system
prompt, server-side tools (web search + web fetch), adaptive thinking and a
higher effort than the voice loop can afford. When it finishes, NOVA speaks a
short summary, and the full report is indexed into long-term memory so
follow-up questions ("what did the research say about X?") are answered by
the normal recall path.
"""

import asyncio
import contextlib
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.agent.specialists import BACKGROUND_SYSTEM
from app.config import Settings
from app.metrics import BACKGROUND_TASKS

log = logging.getLogger(__name__)

MAX_STEPS = 10  # pause_turn continuations
FALLBACK_BETA = "server-side-fallback-2026-07-01"

Progress = Callable[[str], None]  # called with "search" / "fetch" as the sub-agent works


@dataclass
class SubResult:
    summary: str
    report: str
    input_tokens: int = 0
    output_tokens: int = 0


def parse_output(text: str) -> tuple[str, str]:
    """Split 'SUMMARY: ... REPORT: ...' output; tolerate a model that skips the markers."""
    m = re.search(r"SUMMARY:\s*(.+?)\s*REPORT:\s*(.*)", text, re.S | re.I)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    first = re.split(r"\n\s*\n", text.strip(), maxsplit=1)[0]
    return re.sub(r"[#*_`>\[\]]", "", first)[:400].strip(), text.strip()


async def run_subagent(
    client: Any,
    settings: Settings,
    agent: str,
    task: str,
    image: dict | None,
    progress: Progress,
) -> SubResult:
    content: list[dict] = [{"type": "text", "text": task}]
    if image:
        content.append(image)
    messages: list[dict] = [{"role": "user", "content": content}]
    tools = [
        {"type": "web_search_20260209", "name": "web_search", "max_uses": 8},
        {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 5},
    ]
    in_tok = out_tok = 0
    response = None
    for _ in range(MAX_STEPS):
        async with client.beta.messages.stream(
            model=settings.llm_model,
            max_tokens=settings.background_max_tokens,
            system=BACKGROUND_SYSTEM[agent],
            tools=tools,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": settings.background_effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        ) as stream:
            async for event in stream:
                if event.type == "content_block_start" and event.content_block.type == "server_tool_use":
                    progress("fetch" if event.content_block.name == "web_fetch" else "search")
            response = await stream.get_final_message()
        in_tok += response.usage.input_tokens
        out_tok += response.usage.output_tokens
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "pause_turn":  # server tools hit their iteration cap: resume
            break
    assert response is not None
    if response.stop_reason == "refusal":
        raise RuntimeError("The background agent declined this task.")
    text = "".join(b.text for b in response.content if b.type == "text")
    summary, report = parse_output(text)
    return SubResult(summary, report, in_tok, out_tok)


Runner = Callable[[str, str, dict | None, Progress], Awaitable[SubResult]]


@dataclass
class BackgroundTask:
    id: str
    agent: str
    task: str
    status: str = "running"  # running | done | error | cancelled
    created: float = field(default_factory=time.time)
    finished: float | None = None
    summary: str | None = None
    report: str | None = None
    error: str | None = None
    searches: int = 0
    fetches: int = 0
    tokens: int = 0
    handle: asyncio.Task | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent": self.agent,
            "task": self.task,
            "status": self.status,
            "created": self.created,
            "seconds": round((self.finished or time.time()) - self.created, 1),
            "summary": self.summary,
            "report": self.report,
            "error": self.error,
            "searches": self.searches,
            "fetches": self.fetches,
            "tokens": self.tokens,
        }


class TaskManager:
    def __init__(self, runner: Runner, memory: Any = None, max_running: int = 3, timeout_s: float = 300):
        self.runner = runner
        self.memory = memory
        self.max_running = max_running
        self.timeout_s = timeout_s
        self.tasks: dict[str, BackgroundTask] = {}
        self._subscribers: set[Callable[[dict], Awaitable[None]]] = set()

    def subscribe(self, fn: Callable[[dict], Awaitable[None]]) -> None:
        self._subscribers.add(fn)

    def unsubscribe(self, fn: Callable[[dict], Awaitable[None]]) -> None:
        self._subscribers.discard(fn)

    def running(self) -> list[BackgroundTask]:
        return [t for t in self.tasks.values() if t.status == "running"]

    def list(self) -> list[dict]:
        return [t.public() for t in sorted(self.tasks.values(), key=lambda t: t.created, reverse=True)]

    def start(self, agent: str, task: str, image: dict | None = None) -> BackgroundTask:
        if agent not in BACKGROUND_SYSTEM:
            raise ValueError(f"No background agent named {agent!r}")
        if len(self.running()) >= self.max_running:
            raise RuntimeError(f"Already running {self.max_running} background tasks; wait or cancel one.")
        t = BackgroundTask(id=uuid.uuid4().hex[:6], agent=agent, task=task)
        self.tasks[t.id] = t
        t.handle = asyncio.create_task(self._run(t, image), name=f"bg:{t.id}")
        BACKGROUND_TASKS.labels(agent, "started").inc()
        self._emit_soon(t)
        return t

    async def cancel(self, task_id: str) -> bool:
        t = self.tasks.get(task_id)
        if t is None or t.status != "running" or t.handle is None:
            return False
        t.handle.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await t.handle
        if t.status == "running":  # cancelled before its coroutine ever started: _run's finally never ran
            t.status, t.finished = "cancelled", time.time()
            BACKGROUND_TASKS.labels(t.agent, "cancelled").inc()
            await self._emit(t)
        return True

    async def shutdown(self) -> None:
        for t in self.running():
            await self.cancel(t.id)

    def _emit_soon(self, t: BackgroundTask) -> None:
        asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(self._emit(t)))

    async def _emit(self, t: BackgroundTask) -> None:
        event = {"type": "task_update", "task": t.public()}
        for fn in list(self._subscribers):
            with contextlib.suppress(Exception):
                await fn(event)

    async def _run(self, t: BackgroundTask, image: dict | None) -> None:
        def progress(kind: str) -> None:
            if kind == "fetch":
                t.fetches += 1
            else:
                t.searches += 1
            self._emit_soon(t)

        try:
            result = await asyncio.wait_for(self.runner(t.agent, t.task, image, progress), self.timeout_s)
            t.summary, t.report = result.summary, result.report
            t.tokens = result.input_tokens + result.output_tokens
            t.status = "done"
            await self._remember(t)
        except asyncio.CancelledError:
            t.status = "cancelled"
            raise
        except TimeoutError:
            t.status, t.error = "error", f"timed out after {self.timeout_s:.0f} s"
        except Exception as e:
            log.exception("background task %s failed", t.id)
            t.status, t.error = "error", f"{type(e).__name__}: {e}"[:300]
        finally:
            t.finished = time.time()
            BACKGROUND_TASKS.labels(t.agent, t.status).inc()
            await asyncio.shield(self._emit(t))

    async def _remember(self, t: BackgroundTask) -> None:
        if self.memory is None or not t.report:
            return
        from app.memory.ingest import chunk_text

        doc = f"# {t.agent.title()} task: {t.task}\n\n{t.report}"
        try:
            await self.memory.add(chunk_text(doc), "doc", f"{t.agent}-task-{t.id}.md")
        except Exception:
            log.warning("could not index report for task %s", t.id, exc_info=True)
