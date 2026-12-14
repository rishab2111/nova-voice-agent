"""Streaming tool-use agent on the Claude Messages API.

The loop is hosted here (not in a managed sandbox) because its tools act on
the local machine and every millisecond of round-trip counts for voice.

run_turn() is an async generator of AgentEvents. Text deltas are yielded the
moment they arrive so the voice pipeline can start speaking the first sentence
while the model is still writing the rest.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import anthropic

from app.agent.prompts import system_prompt
from app.agent.tools import ToolContext, ToolOutput, ToolRegistry
from app.config import Settings

log = logging.getLogger(__name__)

MAX_STEPS = 8  # model calls per user turn (tool loops)
MAX_JSON_RETRIES = 2
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class TextDelta:
    text: str


@dataclass
class ToolStart:
    name: str
    input: Any
    id: str


@dataclass
class ToolEnd:
    name: str
    id: str
    result: str  # text summary for the UI
    is_error: bool
    preview: str | None = None  # e.g. thumbnail of a screenshot the model looked at


@dataclass
class TurnDone:
    stop_reason: str | None


AgentEvent = TextDelta | ToolStart | ToolEnd | TurnDone


class Agent:
    def __init__(
        self,
        settings: Settings,
        tools: ToolRegistry,
        client: anthropic.AsyncAnthropic,
        mcp: Any = None,  # app.integrations.MCPManager: tools from connected MCP servers
    ):
        self.s = settings
        self.tools = tools
        self.client = client
        self.mcp = mcp
        # Specialist instructions go in as mid-conversation role:"system" messages (cache-safe). Models
        # without support answer 400; then they are folded into the user turn instead.
        self._system_messages = True
        self._system = system_prompt(settings)
        self._tool_defs: list[dict[str, Any]] = tools.schemas()
        if settings.llm_web_search:
            self._tool_defs.append({"type": "web_search_20260209", "name": "web_search", "max_uses": 3})

    async def prewarm(self) -> None:
        """Open the HTTPS connection pool (TLS handshake) before the first real turn."""
        await self.client.models.retrieve(self.s.llm_model)

    def _params(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.s.llm_model,
            "max_tokens": self.s.llm_max_tokens,
            "system": self._system,
            # Built-in tools first (stable cache prefix), then whatever MCP servers are connected now.
            "tools": self._tool_defs + (self.mcp.schemas() if self.mcp else []),
            "messages": history,
            "output_config": {"effort": self.s.llm_effort},
            "cache_control": {"type": "ephemeral"},  # cache system + tools + history prefix
            # On a policy decline, the API re-runs the request on a fallback model in the same call.
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if self.s.llm_fast_mode:
            params["speed"] = "fast"
        return params

    async def run_turn(
        self,
        history: list[dict[str, Any]],
        user_text: str,
        ctx: ToolContext,
        memory_context: str | None = None,
        tool_gate: asyncio.Event | None = None,
        agent_note: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Append the user turn to `history`, stream the reply, run tools, repeat.

        `history` is only ever appended to (never edited), which keeps the prompt
        cache warm and the conversation valid for thinking-block replay. If the
        turn is cancelled (barge-in), it is closed off with a valid message.

        `tool_gate` supports speculative execution: the model may start streaming
        before the user has provably finished speaking, but no local tool runs
        until the gate is set (the turn is committed).

        `agent_note` carries the routed specialist's instructions. It is appended
        after the user turn as a role:"system" message, so the cached prefix
        (system prompt, tools, earlier history) stays byte-identical whichever
        specialist answers.
        """
        now = datetime.now().astimezone().strftime("%A %d %B %Y, %I:%M %p")
        history.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "text", "text": f"<context>local time: {now}</context>"},
                    *(
                        [{"type": "text", "text": f"<memory>\n{memory_context}\n</memory>"}]
                        if memory_context
                        else []
                    ),
                ],
            }
        )
        if agent_note:
            if self._system_messages:
                history.append({"role": "system", "content": agent_note})
            else:
                history[-1]["content"].append({"type": "text", "text": f"<agent>{agent_note}</agent>"})
        spoken: list[str] = []
        try:
            stop_reason = None
            json_retries = 0
            for _ in range(MAX_STEPS):
                try:
                    async with self.client.beta.messages.stream(**self._params(history)) as stream:
                        async for event in stream:
                            if event.type == "text":
                                spoken.append(event.text)
                                yield TextDelta(event.text)
                            elif event.type == "content_block_start":
                                block = event.content_block
                                if block.type == "server_tool_use":
                                    yield ToolStart(block.name, None, block.id)
                                elif block.type == "web_search_tool_result":
                                    yield ToolEnd("web_search", block.tool_use_id, "results received", False)
                        response = await stream.get_final_message()
                    json_retries = 0
                except anthropic.BadRequestError as e:
                    if "role 'system' is not supported" not in str(e) or history[-1]["role"] != "system":
                        raise
                    # Nothing from this turn was accepted yet, so folding the note in edits no cached prefix.
                    note = history.pop()["content"]
                    history[-1]["content"].append({"type": "text", "text": f"<agent>{note}</agent>"})
                    self._system_messages = False
                    log.info("model has no mid-conversation system messages; using in-turn notes")
                    continue
                except ValueError:
                    # Eagerly-streamed tool input that could not be parsed at all: re-issue the step.
                    json_retries += 1
                    if json_retries > MAX_JSON_RETRIES:
                        raise
                    continue

                history.append({"role": "assistant", "content": response.content})
                spoken.clear()
                stop_reason = response.stop_reason

                if stop_reason == "pause_turn":  # server tool hit its iteration limit; resume
                    continue
                if stop_reason == "refusal":
                    yield TextDelta("Sorry, I can't help with that one.")
                    break

                tool_uses = [b for b in response.content if b.type == "tool_use"]
                if not tool_uses:
                    break
                if stop_reason == "max_tokens":
                    # A truncated tool input parses as a valid-looking partial object: don't run it.
                    history.append(_error_results(tool_uses, "Tool input was truncated; not executed."))
                    continue

                if tool_gate is not None:
                    await tool_gate.wait()  # speculative turn: side effects only after commit
                for b in tool_uses:
                    yield ToolStart(b.name, b.input, b.id)
                results = await asyncio.gather(*(self._run_tool(b.name, b.input, ctx) for b in tool_uses))
                tool_results = []
                for b, (out, is_error) in zip(tool_uses, results, strict=True):
                    block = tool_result_block(b.id, out, is_error)
                    if isinstance(out, ToolOutput):
                        yield ToolEnd(b.name, b.id, out.summary, is_error, out.preview)
                    else:
                        yield ToolEnd(b.name, b.id, out, is_error)
                    tool_results.append(block)
                # All results for one assistant turn go back in a single user message.
                history.append({"role": "user", "content": tool_results})
            yield TurnDone(stop_reason)
        finally:
            _close_interrupted_turn(history, "".join(spoken))

    async def _run_tool(self, name: str, args: Any, ctx: ToolContext) -> tuple[str | ToolOutput, bool]:
        if name not in self.tools and self.mcp is not None and name in self.mcp:
            return await self.mcp.call(name, args, ctx.approvals)
        return await self.tools.run(name, args, ctx)


def tool_result_block(tool_use_id: str, out: str | ToolOutput, is_error: bool) -> dict[str, Any]:
    content = out.content if isinstance(out, ToolOutput) else out
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        block["is_error"] = True
    return block


def _error_results(tool_uses: list[Any], message: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": b.id, "content": message, "is_error": True}
            for b in tool_uses
        ],
    }


def _close_interrupted_turn(history: list[dict[str, Any]], partial: str) -> None:
    """Leave `history` ending in a valid state after a cancellation, by appending only."""
    if not history:
        return
    last = history[-1]
    if last["role"] in ("user", "system"):
        # The user's turn (or a tool-result turn) never got a reply.
        note = f"{partial} [interrupted]".strip()
        history.append({"role": "assistant", "content": [{"type": "text", "text": note}]})
        return
    # Assistant turn with tool calls that never got results
    pending = [b for b in last["content"] if getattr(b, "type", None) == "tool_use"]
    if pending:
        history.append(_error_results(pending, "Interrupted by the user before this ran."))
        history.append(
            {"role": "assistant", "content": [{"type": "text", "text": "[interrupted by the user]"}]}
        )
