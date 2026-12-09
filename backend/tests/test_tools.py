import asyncio
import json
from types import SimpleNamespace

import pytest

from app.agent.agent import _close_interrupted_turn
from app.agent.tools import ToolContext, registry


@pytest.fixture
def ctx(tmp_path):
    events: list[dict] = []

    async def notify(e):
        events.append(e)

    c = ToolContext(data_dir=tmp_path, notify=notify)
    c.events = events  # type: ignore[attr-defined]
    return c


def test_schemas_are_strict_and_sorted():
    schemas = registry.schemas()
    names = [s["name"] for s in schemas]
    assert names == sorted(names)
    for s in schemas:
        assert s["strict"] is True
        assert s["input_schema"]["additionalProperties"] is False
        for prop in s["input_schema"].get("properties", {}).values():
            assert "minimum" not in prop and "default" not in prop and "title" not in prop


async def test_invalid_input_is_reported_not_raised(ctx):
    text, is_error = await registry.run("set_timer", {"seconds": "soon"}, ctx)
    assert is_error and "INVALID_INPUT" in text


async def test_unknown_tool(ctx):
    _, is_error = await registry.run("format_disk", {}, ctx)
    assert is_error


async def test_notes_roundtrip(ctx):
    await registry.run("save_note", {"text": "Favourite colour is teal"}, ctx)
    text, is_error = await registry.run("list_notes", {}, ctx)
    assert not is_error and json.loads(text)[0]["text"] == "Favourite colour is teal"


async def test_timer_fires_notification(ctx):
    _, is_error = await registry.run("set_timer", {"seconds": 1, "label": "tea"}, ctx)
    assert not is_error
    await asyncio.sleep(1.2)
    assert ctx.events == [{"type": "timer_done", "label": "tea"}]


async def test_open_website_rejects_garbage(ctx):
    text, is_error = await registry.run("open_website", {"url": "javascript:alert(1)"}, ctx)
    assert is_error


async def test_open_application_rejects_shell_metacharacters(ctx):
    _, is_error = await registry.run("open_application", {"name": "calc & del C:\\x"}, ctx)
    assert is_error


def test_interrupted_user_turn_gets_closed():
    history = [{"role": "user", "content": "hi"}]
    _close_interrupted_turn(history, "Hello the")
    assert history[-1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello the [interrupted]"}],
    }


def test_pending_tool_calls_get_error_results():
    tool_use = SimpleNamespace(type="tool_use", id="toolu_1")
    history = [{"role": "user", "content": "x"}, {"role": "assistant", "content": [tool_use]}]
    _close_interrupted_turn(history, "")
    assert history[2]["content"][0]["tool_use_id"] == "toolu_1"
    assert history[3]["role"] == "assistant"


def test_completed_turn_is_untouched():
    text = SimpleNamespace(type="text", text="ok")
    history = [{"role": "user", "content": "x"}, {"role": "assistant", "content": [text]}]
    _close_interrupted_turn(history, "")
    assert len(history) == 2
