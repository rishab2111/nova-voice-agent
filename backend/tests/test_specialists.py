"""Phase 6: router, specialist notes in the agent loop, background sub-agents and delegation."""

import asyncio
import copy
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from app.agent.agent import Agent, TurnDone, _close_interrupted_turn
from app.agent.background import SubResult, TaskManager, parse_output, run_subagent
from app.agent.router import Router
from app.agent.specialists import SPECIALISTS
from app.agent.tools import ToolContext, registry
from app.config import Settings
from app.memory.embeddings import HashEmbedder


# ---------------------------------------------------------------- fakes
def message(text: str = "Hi there.", stop: str = "end_turn", blocks=None):
    content = blocks if blocks is not None else [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(
        content=content, stop_reason=stop, usage=SimpleNamespace(input_tokens=10, output_tokens=5)
    )


class FakeStream:
    def __init__(self, final, events=()):
        self.final, self.events = final, list(events)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for e in self.events:
            yield e

    async def get_final_message(self):
        return self.final


class FakeClient:
    def __init__(self, finals, errors=(), events=()):
        self.finals, self.errors, self.events = list(finals), list(errors), list(events)
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **params):
        self.calls.append(copy.deepcopy(params))
        if self.errors:
            raise self.errors.pop(0)
        return FakeStream(self.finals.pop(0), self.events.pop(0) if self.events else ())


async def noop(_):
    pass


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(data_dir=tmp_path, notify=noop)


async def drain(gen):
    return [ev async for ev in gen]


# ---------------------------------------------------------------- router
@pytest.mark.parametrize(
    ("text", "agent"),
    [
        ("open youtube", "system"),
        ("turn the volume down", "system"),
        ("why is my python code throwing an error", "coding"),
        ("what's the latest news on AI", "research"),
        ("tell me a joke", "general"),
    ],
)
def test_keyword_router(text, agent):
    route = Router(None).route(text)
    assert route.agent == agent and route.method in ("cues", "default")


def test_semantic_router_scores_every_specialist():
    router = Router(HashEmbedder())
    route = router.route("set a five minute timer for tea")
    assert route.method == "semantic" and route.agent == "system"
    assert set(route.scores) == set(SPECIALISTS) and route.ms < 50


# ---------------------------------------------------------------- agent loop
async def test_specialist_note_is_a_system_message_after_the_user_turn(ctx):
    client = FakeClient([message("Opening it.")])
    agent = Agent(Settings(llm_web_search=False), registry, client)
    history: list = []
    events = await drain(agent.run_turn(history, "open youtube", ctx, agent_note="Agent: system operator."))

    sent = client.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "system"]
    assert sent[1]["content"] == "Agent: system operator."
    assert [m["role"] for m in history] == ["user", "system", "assistant"]  # append-only, valid order
    # The cached prefix is untouched: same system prompt and tool list as a turn without a note.
    assert client.calls[0]["system"] == agent._params([])["system"]
    assert isinstance(events[-1], TurnDone) and events[-1].stop_reason == "end_turn"


async def test_models_without_system_messages_fall_back_to_an_in_turn_note(ctx):
    err = anthropic.BadRequestError(
        "role 'system' is not supported on this model",
        response=httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com")),
        body=None,
    )
    client = FakeClient([message()], errors=[err])
    agent = Agent(Settings(llm_web_search=False), registry, client)
    history: list = []
    await drain(agent.run_turn(history, "hello", ctx, agent_note="Agent: general."))

    retried = client.calls[1]["messages"]
    assert [m["role"] for m in retried] == ["user"]
    assert retried[0]["content"][-1]["text"] == "<agent>Agent: general.</agent>"
    assert agent._system_messages is False
    # Later turns go straight to the fallback form.
    client.finals.append(message())
    await drain(agent.run_turn(history, "again", ctx, agent_note="Agent: general."))
    assert history[-2]["role"] == "user" and history[-2]["content"][-1]["text"].startswith("<agent>")


def test_interrupted_turn_after_a_system_note_is_closed():
    history = [{"role": "user", "content": "hi"}, {"role": "system", "content": "Agent: general."}]
    _close_interrupted_turn(history, "Hel")
    assert history[-1]["role"] == "assistant" and "interrupted" in history[-1]["content"][0]["text"]


# ---------------------------------------------------------------- background sub-agents
def test_parse_output():
    summary, report = parse_output("SUMMARY: Rust is faster here.\nREPORT:\n# Findings\n- a\n")
    assert summary == "Rust is faster here." and report.startswith("# Findings")
    summary, report = parse_output("## Answer\n\nPlain text without markers.")
    assert summary == "Answer" and "Plain text" in report


async def test_run_subagent_resumes_paused_turns_and_counts_tool_use():
    search = SimpleNamespace(
        type="content_block_start", content_block=SimpleNamespace(type="server_tool_use", name="web_search")
    )
    fetch = SimpleNamespace(
        type="content_block_start", content_block=SimpleNamespace(type="server_tool_use", name="web_fetch")
    )
    client = FakeClient(
        [message("", stop="pause_turn", blocks=[]), message("SUMMARY: Done.\nREPORT:\nBody")],
        events=[[search, search], [fetch]],
    )
    seen: list[str] = []
    result = await run_subagent(client, Settings(), "research", "Compare X and Y", None, seen.append)

    assert (result.summary, result.report) == ("Done.", "Body")
    assert seen == ["search", "search", "fetch"]
    assert len(client.calls) == 2 and result.input_tokens == 20
    first = client.calls[0]
    assert first["thinking"] == {"type": "adaptive"} and first["output_config"] == {"effort": "high"}
    assert {t["type"] for t in first["tools"]} == {"web_search_20260209", "web_fetch_20260209"}
    assert [m["role"] for m in client.calls[1]["messages"]] == [
        "user",
        "assistant",
    ]  # resumed, no new user turn


class FakeMemory:
    def __init__(self):
        self.added: list[tuple] = []

    async def add(self, texts, kind, source):
        self.added.append((texts, kind, source))
        return list(range(len(texts)))


async def test_task_manager_lifecycle_and_memory():
    async def runner(agent, task, image, progress):
        progress("search")
        await asyncio.sleep(0.01)
        return SubResult("Short answer.", "# Report\nDetails", 100, 50)

    memory = FakeMemory()
    events: list[dict] = []

    async def sub(e):
        events.append(e["task"]["status"])

    tm = TaskManager(runner, memory=memory)
    tm.subscribe(sub)
    t = tm.start("research", "Best laptops for students")
    await t.handle
    await asyncio.sleep(0.01)

    assert t.status == "done" and t.summary == "Short answer." and t.searches == 1 and t.tokens == 150
    assert events[0] == "running" and events[-1] == "done"
    texts, kind, source = memory.added[0]
    assert kind == "doc" and source == f"research-task-{t.id}.md" and "Best laptops" in texts[0]


async def test_task_manager_limits_cancels_and_reports_errors():
    gate = asyncio.Event()

    async def slow(agent, task, image, progress):
        await gate.wait()
        return SubResult("s", "r")

    tm = TaskManager(slow, max_running=2)
    a, _ = tm.start("research", "one"), tm.start("coding", "two")
    with pytest.raises(RuntimeError, match="Already running"):
        tm.start("research", "three")
    assert await tm.cancel(a.id) and a.status == "cancelled"
    with pytest.raises(ValueError):
        tm.start("cooking", "nope")
    await tm.shutdown()

    async def boom(*_):
        raise RuntimeError("search quota exceeded")

    bad = TaskManager(boom).start("research", "x")
    await bad.handle
    assert bad.status == "error" and "quota" in bad.error

    async def hang(*_):
        await asyncio.sleep(10)

    late = TaskManager(hang, timeout_s=0.05).start("research", "x")
    await late.handle
    assert late.status == "error" and "timed out" in late.error


# ---------------------------------------------------------------- delegation tools
async def test_delegate_task_tool(ctx):
    async def runner(agent, task, image, progress):
        return SubResult("ok", "report")

    text, is_error = await registry.run(
        "delegate_task", {"agent": "research", "task": "Compare EVs", "include_screen": False}, ctx
    )
    assert is_error and "not available" in text

    ctx.tasks = TaskManager(runner)
    text, is_error = await registry.run(
        "delegate_task", {"agent": "research", "task": "Compare EVs", "include_screen": False}, ctx
    )
    assert not is_error and "Started background research task" in text
    await asyncio.sleep(0.02)
    listed, _ = await registry.run("list_background_tasks", {}, ctx)
    assert '"status": "done"' in listed
    text, _ = await registry.run("cancel_background_task", {"task_id": "nope"}, ctx)
    assert "No running task" in text
