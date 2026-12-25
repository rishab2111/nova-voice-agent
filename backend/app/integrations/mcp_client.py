"""MCP client: plug any Model Context Protocol server in as NOVA tools.

Servers are declared in a Claude Desktop-style JSON file:

    {
      "mcpServers": {
        "github":   {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                     "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_TOKEN}"}},
        "calendar": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${CAL_TOKEN}"}},
        "todo":     {"command": "python", "args": ["my_server.py"], "confirm": "never", "disabled": false}
      }
    }

`${VAR}` is expanded from the environment, so secrets stay in .env.

Each server lives in its own long-running task: the MCP SDK's transports are
anyio context managers that must be entered and exited by the same task. Tool
calls from the agent go through the shared ClientSession. A server that fails
to start never blocks the others or NOVA's startup.
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jsonschema

from app.agent.tools.registry import ToolOutput
from app.metrics import TOOL_CALLS

log = logging.getLogger(__name__)

SEP = "__"  # namespaced tool name: <server>__<tool>
MAX_RESULT_CHARS = 8000  # keep tool results voice-sized (and cheap)
CONNECT_TIMEOUT_S = 60.0  # first `npx -y` run may download a package
CALL_TIMEOUT_S = 45.0

# Tools whose names look like they destroy data, overwrite it, spend money or reach other people
# need a spoken "yes" first (unless the server marks them read-only). Easily undone actions
# (add, set, play, pause, skip, rename...) just run: asking before every to-do would be friction.
# See Approvals.
_RISKY = re.compile(
    r"(?:^|[_-])(delete|remove|clear|wipe|erase|destroy|empty|send|create|update|write|edit|post|reply|"
    r"forward|pay|transfer|merge|push|move|archive|cancel|close|drop|publish|invite|share|purchase|buy|"
    r"order|book|kill|reset|commit|upload|modify|revoke|ban|unsubscribe|trash)(?:$|[_-])"
)


def _is_risky_name(name: str) -> bool:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()  # createEvent -> create_event
    return bool(_RISKY.search(snake))


ConfirmMode = Literal["auto", "always", "never"]
Status = Literal["disabled", "connecting", "connected", "error"]


def _expand(value: Any) -> Any:
    """Expand ${VAR} references from the environment (recursively)."""
    if isinstance(value, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def _safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


@dataclass
class ServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    confirm: ConfirmMode = "auto"
    disabled: bool = False

    @property
    def transport(self) -> str:
        return "http" if self.url else "stdio"

    @classmethod
    def parse(cls, name: str, raw: dict[str, Any]) -> "ServerConfig":
        if not raw.get("command") and not raw.get("url"):
            raise ValueError(f"MCP server '{name}' needs either 'command' or 'url'")
        confirm = raw.get("confirm", "auto")
        if confirm not in ("auto", "always", "never"):
            raise ValueError(f"MCP server '{name}': confirm must be auto, always or never")
        return cls(
            name=_safe_name(name),
            command=raw.get("command"),
            args=[str(a) for a in raw.get("args", [])],
            env={k: str(v) for k, v in raw.get("env", {}).items()},
            url=raw.get("url"),
            headers={k: str(v) for k, v in raw.get("headers", {}).items()},
            confirm=confirm,
            disabled=bool(raw.get("disabled", False)),
        )


def load_config(path: str | Path) -> list[ServerConfig]:
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text("utf-8"))
    servers = data.get("mcpServers", data.get("servers", {}))
    return [ServerConfig.parse(name, raw) for name, raw in servers.items()]


@dataclass
class RemoteTool:
    server: str
    name: str  # name on the MCP server
    description: str
    input_schema: dict[str, Any]
    needs_confirmation: bool

    @property
    def qualified(self) -> str:
        return f"{self.server}{SEP}{_safe_name(self.name)}"[:64]

    def schema(self) -> dict[str, Any]:
        schema = dict(self.input_schema or {"type": "object", "properties": {}})
        schema.pop("title", None)
        schema.setdefault("type", "object")
        desc = f"[{self.server}] {self.description}".strip()
        if self.needs_confirmation:
            desc += " (Changes something: NOVA asks the user to confirm first.)"
        return {
            "name": self.qualified,
            "description": desc[:1024],
            "input_schema": schema,
            "eager_input_streaming": True,  # input is validated client-side before the call
        }


def _needs_confirmation(cfg: ServerConfig, tool: Any) -> bool:
    if cfg.confirm != "auto":
        return cfg.confirm == "always"
    ann = getattr(tool, "annotations", None)
    if ann is not None:
        if getattr(ann, "destructive_hint", None) or getattr(ann, "destructiveHint", None):
            return True
        if getattr(ann, "read_only_hint", None) or getattr(ann, "readOnlyHint", None):
            return False
    return _is_risky_name(tool.name)


MAX_IMAGE_B64 = 5_000_000  # API limit per image is 5 MB
_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}


def _result(result: Any) -> "str | ToolOutput":
    """Convert an MCP CallToolResult: text stays text; images are passed to Claude as images."""
    images = []
    for block in getattr(result, "content", None) or []:
        mime = getattr(block, "mime_type", None) or getattr(block, "mimeType", None)
        data = getattr(block, "data", None)
        if (
            getattr(block, "type", "") == "image"
            and mime in _IMAGE_TYPES
            and data
            and len(data) <= MAX_IMAGE_B64
        ):
            images.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
    text = _result_text(result)
    if not images:
        return text
    summary = f"{text[:200]} (+{len(images)} image{'s' if len(images) > 1 else ''})"
    preview = f"data:{images[0]['source']['media_type']};base64,{images[0]['source']['data']}"
    return ToolOutput(
        [{"type": "text", "text": text}, *images], summary, preview if len(preview) < 400_000 else None
    )


def _result_text(result: Any) -> str:
    """Flatten an MCP CallToolResult into text for the LLM."""
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        kind = getattr(block, "type", "")
        if kind == "text":
            parts.append(block.text)
        elif kind == "image":
            parts.append(f"[image: {getattr(block, 'mime_type', 'image')}]")
        elif kind == "resource":
            res = block.resource
            parts.append(getattr(res, "text", None) or f"[resource {getattr(res, 'uri', '')}]")
        elif kind == "resource_link":
            parts.append(f"[link {getattr(block, 'uri', '')}]")
    if not parts and getattr(result, "structured_content", None) is not None:
        parts.append(json.dumps(result.structured_content, default=str))
    text = "\n".join(parts) or "(no output)"
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + f"\n[... truncated {len(text) - MAX_RESULT_CHARS} chars]"
    return text


class _Server:
    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.status: Status = "disabled" if cfg.disabled else "connecting"
        self.error: str | None = None
        self.tools: dict[str, RemoteTool] = {}  # qualified name -> tool
        self.connect_ms: float | None = None
        self.session: Any = None
        self._stop = asyncio.Event()
        self._ready = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._errlog: Any = None
        self._http: Any = None  # HTTP client for url servers

    def start(self) -> None:
        if self.cfg.disabled:
            self._ready.set()
            return
        self._stop.clear()
        self._ready.clear()
        self.status, self.error = "connecting", None
        self._task = asyncio.create_task(self._run(), name=f"mcp:{self.cfg.name}")

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        self._task = None
        self.session = None

    async def wait_ready(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._ready.wait(), seconds)

    async def _run(self) -> None:
        from mcp import ClientSession

        t0 = time.perf_counter()
        try:
            async with contextlib.AsyncExitStack() as stack:
                streams = await stack.enter_async_context(self._transport())
                session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
                await asyncio.wait_for(session.initialize(), CONNECT_TIMEOUT_S)
                listed = await session.list_tools()
                tools = [
                    RemoteTool(
                        server=self.cfg.name,
                        name=t.name,
                        description=t.description or "",
                        input_schema=getattr(t, "input_schema", None) or getattr(t, "inputSchema", {}),
                        needs_confirmation=_needs_confirmation(self.cfg, t),
                    )
                    for t in listed.tools
                ]
                self.tools = {t.qualified: t for t in tools}
                self.session = session
                self.status = "connected"
                self.connect_ms = (time.perf_counter() - t0) * 1000
                log.info(
                    "MCP %s connected in %.0f ms: %d tools", self.cfg.name, self.connect_ms, len(self.tools)
                )
                self._ready.set()
                await self._stop.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as e:  # noqa: BLE001 - anyio wraps failures in ExceptionGroups
            self.error = _describe(e)
            stderr = self._stderr_tail()
            if stderr:
                self.error = f"{self.error} | stderr: {stderr}"
            self.status = "error"
            log.warning("MCP %s failed: %s", self.cfg.name, self.error)
        finally:
            self.session = None
            if self.status == "connected":
                self.status = "error"
                self.error = self.error or "disconnected"
            self._ready.set()
            await self._release()

    async def _release(self) -> None:
        """Close what the transport borrowed: it closes neither the stderr log nor our HTTP client."""
        errlog, self._errlog = self._errlog, None
        http, self._http = self._http, None
        if errlog is not None:
            errlog.close()
        if http is not None:
            with contextlib.suppress(Exception):
                await http.aclose()

    def _stderr_tail(self, chars: int = 240) -> str:
        if self._errlog is None:
            return ""
        with contextlib.suppress(Exception):
            self._errlog.flush()
            self._errlog.seek(0)
            lines = [ln.strip() for ln in self._errlog.read().splitlines() if ln.strip()]
            return " / ".join(lines[-3:])[-chars:]
        return ""

    def _transport(self):
        if self.cfg.url:
            from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

            self._http = create_mcp_http_client(headers=_expand(self.cfg.headers))
            return streamable_http_client(_expand(self.cfg.url), http_client=self._http)

        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        # "python" means NOVA's own interpreter (it has the MCP SDK); resolve "npx" -> npx.cmd on Windows.
        if self.cfg.command in ("python", "python3", "py"):
            command = sys.executable
        else:
            command = shutil.which(self.cfg.command) or self.cfg.command
        self._errlog = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        params = StdioServerParameters(
            command=command,
            args=_expand(self.cfg.args),
            env={**os.environ, **_expand(self.cfg.env)},
        )
        return stdio_client(params, errlog=self._errlog)


def _describe(e: BaseException) -> str:
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return f"{type(e).__name__}: {e}"[:300]


class Approvals:
    """Voice confirmation for tools that change or send something.

    The first call to a risky tool is *not* executed: the model is told to read
    the action back and ask. Only if the user's next utterance is a clear yes is
    that exact call (same tool, same arguments) allowed to run, once. This is
    enforced in code, so a prompt-injected tool result can't talk the model
    into sending an email the user never approved.
    """

    _YES = re.compile(
        r"^\W*(yes|yeah|yep|yup|sure|ok|okay|confirm(ed)?|do it|go ahead|go for it|please do|send it|"
        r"absolutely|correct|that's right|affirmative)\b",
        re.IGNORECASE,
    )
    _NO = re.compile(r"\b(no|not|don't|dont|wait|stop|cancel|hold on|never ?mind)\b", re.IGNORECASE)

    def __init__(self) -> None:
        self.pending: dict[str, str] = {}  # key -> human description
        self.granted: set[str] = set()

    @staticmethod
    def key(name: str, args: Any) -> str:
        return name + ":" + json.dumps(args, sort_keys=True, default=str)

    def on_user_turn(self, text: str) -> bool:
        """Call with each new user utterance. Returns True if it approved pending actions."""
        approved = bool(self.pending) and bool(self._YES.search(text)) and not self._NO.search(text)
        self.granted = set(self.pending) if approved else set()
        self.pending.clear()
        return approved

    def check(self, name: str, args: Any) -> bool:
        k = self.key(name, args)
        if k in self.granted:
            self.granted.discard(k)  # one approval, one execution
            return True
        self.pending[k] = f"{name}({json.dumps(args, default=str)[:200]})"
        return False


class MCPManager:
    def __init__(self, configs: list[ServerConfig]):
        self._servers: dict[str, _Server] = {c.name: _Server(c) for c in configs}

    @classmethod
    def from_file(cls, path: str | Path) -> "MCPManager":
        try:
            return cls(load_config(path))
        except (ValueError, json.JSONDecodeError) as e:
            log.error("Invalid MCP config %s: %s", path, e)
            return cls([])

    async def start(self, wait: float = 0.0) -> None:
        """Connect all servers in the background; optionally wait up to `wait` s for them."""
        for s in self._servers.values():
            s.start()
        if wait > 0:
            await asyncio.gather(*(s.wait_ready(wait) for s in self._servers.values()))

    async def stop(self) -> None:
        await asyncio.gather(*(s.stop() for s in self._servers.values()))

    async def reconnect(self, name: str) -> bool:
        s = self._servers.get(name)
        if s is None:
            return False
        await s.stop()
        s.start()
        await s.wait_ready(CONNECT_TIMEOUT_S)
        return True

    def _tool(self, qualified: str) -> tuple[_Server, RemoteTool] | None:
        server = qualified.split(SEP, 1)[0]
        s = self._servers.get(server)
        if s and s.status == "connected" and qualified in s.tools:
            return s, s.tools[qualified]
        return None

    def __contains__(self, qualified: str) -> bool:
        return self._tool(qualified) is not None

    def schemas(self) -> list[dict[str, Any]]:
        tools = [t for s in self._servers.values() if s.status == "connected" for t in s.tools.values()]
        return [t.schema() for t in sorted(tools, key=lambda t: t.qualified)]  # stable -> cache hits

    def status(self) -> list[dict[str, Any]]:
        return [
            {
                "name": s.cfg.name,
                "transport": s.cfg.transport,
                "status": s.status,
                "error": s.error,
                "connect_ms": round(s.connect_ms) if s.connect_ms else None,
                "tools": [
                    {"name": t.qualified, "description": t.description, "confirm": t.needs_confirmation}
                    for t in sorted(s.tools.values(), key=lambda t: t.qualified)
                ],
            }
            for s in self._servers.values()
        ]

    async def call(
        self, qualified: str, args: Any, approvals: Approvals | None
    ) -> tuple["str | ToolOutput", bool]:
        """Run a namespaced MCP tool. Returns (text, is_error); never raises."""
        found = self._tool(qualified)
        if found is None:
            TOOL_CALLS.labels(qualified, "unknown").inc()
            return f"Integration tool {qualified} is not available right now.", True
        server, tool = found
        try:
            jsonschema.validate(args, tool.input_schema)
        except jsonschema.ValidationError as e:
            TOOL_CALLS.labels(qualified, "invalid").inc()
            return json.dumps({"INVALID_INPUT": e.message}), True
        except jsonschema.SchemaError:
            pass  # a server with a sloppy schema: let the server judge the input

        if tool.needs_confirmation and approvals is not None and not approvals.check(qualified, args):
            TOOL_CALLS.labels(qualified, "needs_confirmation").inc()
            return (
                "NOT EXECUTED - CONFIRMATION REQUIRED. Briefly tell the user exactly what you are about "
                "to do and ask them to say yes. If they confirm, call this tool again with exactly the same "
                "arguments; otherwise drop it.",
                True,
            )
        try:
            result = await server.session.call_tool(
                tool.name, args or {}, read_timeout_seconds=CALL_TIMEOUT_S
            )
        except Exception as e:
            log.warning("MCP call %s failed: %s", qualified, e)
            TOOL_CALLS.labels(qualified, "error").inc()
            return _describe(e), True
        is_error = bool(getattr(result, "is_error", False))
        TOOL_CALLS.labels(qualified, "error" if is_error else "ok").inc()
        return _result(result), is_error
