"""MCP integration tests against a real stdio MCP server (tests/fixtures/demo_mcp_server.py)."""

import json
import sys
from pathlib import Path

import pytest

from app.agent.agent import Agent
from app.agent.tools import ToolContext, registry
from app.config import Settings
from app.integrations import Approvals, MCPManager, ServerConfig, load_config
from app.integrations.mcp_client import _is_risky_name

DEMO = str(Path(__file__).parent / "fixtures" / "demo_mcp_server.py")


def demo_config(**kw) -> ServerConfig:
    return ServerConfig(name="demo", command=sys.executable, args=[DEMO], **kw)


@pytest.fixture
async def mcp():
    manager = MCPManager([demo_config(), ServerConfig(name="broken", command="definitely-not-a-real-binary")])
    await manager.start(wait=30)
    yield manager
    await manager.stop()


async def test_connects_and_namespaces_tools(mcp):
    status = {s["name"]: s for s in mcp.status()}
    assert status["demo"]["status"] == "connected"
    tools = {t["name"]: t for t in status["demo"]["tools"]}
    assert set(tools) == {"demo__add_todo", "demo__list_todos", "demo__remove_todo", "demo__delete_all_todos"}
    assert tools["demo__remove_todo"]["confirm"] and tools["demo__delete_all_todos"]["confirm"]
    assert not tools["demo__list_todos"]["confirm"] and not tools["demo__add_todo"]["confirm"]
    names = [s["name"] for s in mcp.schemas()]
    assert names == sorted(names) and "demo__list_todos" in mcp


async def test_broken_server_is_isolated(mcp):
    status = {s["name"]: s for s in mcp.status()}
    assert status["broken"]["status"] == "error" and status["broken"]["error"]
    assert all(not s["name"].startswith("broken") for s in mcp.schemas())


async def test_read_only_tool_runs_without_confirmation(mcp):
    text, is_error = await mcp.call("demo__list_todos", {}, Approvals())
    assert not is_error


async def test_risky_tool_needs_a_spoken_yes(mcp):
    approvals = Approvals()
    args = {"item": "buy milk"}

    # Adding is easily undone, so it just runs; removing needs a yes.
    text, is_error = await mcp.call("demo__add_todo", args, approvals)
    assert not is_error and "buy milk" in text

    text, is_error = await mcp.call("demo__remove_todo", args, approvals)
    assert is_error and "CONFIRMATION REQUIRED" in text

    assert approvals.on_user_turn("yes, go ahead")
    text, is_error = await mcp.call("demo__remove_todo", args, approvals)
    assert not is_error and "Removed 'buy milk'" in text

    # One approval buys exactly one execution.
    text, is_error = await mcp.call("demo__remove_todo", args, approvals)
    assert is_error and "CONFIRMATION REQUIRED" in text


async def test_approval_is_bound_to_the_exact_arguments(mcp):
    approvals = Approvals()
    await mcp.call("demo__remove_todo", {"item": "buy milk"}, approvals)
    approvals.on_user_turn("yes")
    text, is_error = await mcp.call("demo__remove_todo", {"item": "wire 5000 dollars"}, approvals)
    assert is_error and "CONFIRMATION REQUIRED" in text


async def test_no_or_unrelated_reply_cancels(mcp):
    approvals = Approvals()
    await mcp.call("demo__delete_all_todos", {}, approvals)
    assert not approvals.on_user_turn("no, wait")
    text, is_error = await mcp.call("demo__delete_all_todos", {}, approvals)
    assert is_error and "CONFIRMATION REQUIRED" in text

    approvals.on_user_turn("what's the weather like?")
    text, is_error = await mcp.call("demo__delete_all_todos", {}, approvals)
    assert is_error and "CONFIRMATION REQUIRED" in text


async def test_invalid_input_is_rejected_before_the_call(mcp):
    text, is_error = await mcp.call("demo__list_todos", None, Approvals())  # not an object
    assert is_error and "INVALID_INPUT" in text
    text, is_error = await mcp.call("demo__add_todo", {}, None)  # missing required "item"
    assert is_error and "INVALID_INPUT" in text


async def test_unknown_tool(mcp):
    text, is_error = await mcp.call("demo__nope", {}, Approvals())
    assert is_error and "not available" in text


async def test_agent_dispatches_to_mcp(mcp, tmp_path):
    async def notify(_):
        pass

    agent = Agent(Settings(), registry, client=None, mcp=mcp)
    ctx = ToolContext(data_dir=tmp_path, notify=notify, approvals=Approvals())
    text, is_error = await agent._run_tool("demo__list_todos", {}, ctx)
    assert not is_error
    text, is_error = await agent._run_tool("get_datetime", {}, ctx)  # built-ins still work
    assert not is_error
    assert "demo__list_todos" in [t["name"] for t in agent._params([])["tools"]]


def test_config_file_and_env_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_TEST_TOKEN", "s3cret")
    cfg = tmp_path / "mcp.json"
    cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "git hub": {
                        "command": "npx",
                        "args": ["-y", "pkg"],
                        "env": {"TOKEN": "${NOVA_TEST_TOKEN}"},
                    },
                    "cal": {"url": "https://example.com/mcp", "confirm": "always", "disabled": True},
                }
            }
        )
    )
    servers = {s.name: s for s in load_config(cfg)}
    assert set(servers) == {"git_hub", "cal"}
    assert servers["git_hub"].transport == "stdio" and servers["cal"].transport == "http"
    assert servers["cal"].disabled and servers["cal"].confirm == "always"
    from app.integrations.mcp_client import _expand

    assert _expand(servers["git_hub"].env) == {"TOKEN": "s3cret"}
    assert load_config(tmp_path / "missing.json") == []


def test_risky_name_heuristic():
    for risky in [
        "send_email",
        "createEvent",
        "delete-file",
        "gmail_send_message",
        "merge_pull_request",
        "delete_all_todos",
        "clear_list",
        "empty_trash",
        "buy_item",
        "share_doc",
    ]:
        assert _is_risky_name(risky), risky
    for safe in [
        "get_settings",
        "list_events",
        "search_emails",
        "read_file",
        "get_issue",
        "assets_list",
        "add_todo",
        "set_volume",
        "play_track",
        "pause",
        "skip_song",
        "rename_tab",
    ]:
        assert not _is_risky_name(safe), safe


async def test_python_command_uses_novas_interpreter_and_reports_stderr(tmp_path):
    crash = tmp_path / "crash.py"
    crash.write_text("import sys\nprint('boom: missing token', file=sys.stderr)\nsys.exit(1)\n")
    manager = MCPManager(
        [
            ServerConfig(name="demo", command="python", args=[DEMO]),
            ServerConfig(name="crash", command="python", args=[str(crash)]),
        ]
    )
    await manager.start(wait=30)
    try:
        status = {s["name"]: s for s in manager.status()}
        assert status["demo"]["status"] == "connected"
        assert status["crash"]["status"] == "error" and "boom: missing token" in status["crash"]["error"]
    finally:
        await manager.stop()


async def test_stop_releases_the_stderr_log(mcp):
    server = mcp._servers["demo"]
    errlog = server._errlog
    await mcp.stop()
    assert errlog.closed and server._errlog is None
