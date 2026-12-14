"""A small typed tool registry.

Each tool declares a Pydantic input model; the registry turns it into a strict
JSON schema for the LLM and validates every model-supplied input before the
tool runs (inputs stream eagerly and are *not* validated server-side).
"""

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from app.metrics import TOOL_CALLS

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    """What a tool may touch: a data directory and a channel back to the client."""

    data_dir: Path
    notify: Callable[[dict[str, Any]], Awaitable[None]]
    background: set = field(default_factory=set)  # strong refs to background tasks
    memory: Any = None  # app.memory.MemoryStore, when enabled
    approvals: Any = None  # app.integrations.Approvals: spoken yes before risky actions
    tasks: Any = None  # app.agent.background.TaskManager: background sub-agents


@dataclass
class ToolOutput:
    """A tool result richer than text, e.g. a screenshot for Claude to look at."""

    content: list[dict[str, Any]]  # Messages API content blocks (text / image) for the tool_result
    summary: str  # short text for logs and the UI
    preview: str | None = None  # small data: URL shown in the UI


ToolFn = Callable[[Any, ToolContext], Awaitable[Any]]

# Strict tool schemas support a subset of JSON Schema. Range/length limits are
# moved into the description (the model still sees them) and enforced by Pydantic.
_CONSTRAINT_KEYS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "default",
)


def _move_constraints_to_description(prop: dict[str, Any]) -> None:
    prop.pop("title", None)
    notes = [f"{k}={prop.pop(k)}" for k in _CONSTRAINT_KEYS if k in prop]
    if notes:
        prop["description"] = (prop.get("description", "") + f" ({', '.join(notes)})").strip()


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: ToolFn

    def schema(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            _move_constraints_to_description(prop)
        schema["additionalProperties"] = False
        schema.setdefault("required", [])
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
            "strict": True,
            "eager_input_streaming": True,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(self, name: str, description: str, input_model: type[BaseModel]):
        def decorator(fn: ToolFn) -> ToolFn:
            if name in self._tools:
                raise ValueError(f"duplicate tool {name}")
            self._tools[name] = Tool(name, description, input_model, fn)
            return fn

        return decorator

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        # Sorted for a byte-stable prefix -> prompt-cache hits.
        return [self._tools[n].schema() for n in self.names()]

    async def run(self, name: str, raw_input: Any, ctx: ToolContext) -> tuple["str | ToolOutput", bool]:
        """Execute a tool. Returns (result_text, is_error); never raises."""
        tool = self._tools.get(name)
        if tool is None:
            TOOL_CALLS.labels(name, "unknown").inc()
            return f"Unknown tool: {name}", True
        try:
            args = tool.input_model.model_validate(raw_input)
        except ValidationError as e:
            TOOL_CALLS.labels(name, "invalid").inc()
            return json.dumps({"INVALID_INPUT": json.loads(e.json(include_url=False))}), True
        try:
            result = await tool.fn(args, ctx)
        except Exception as e:  # tool bugs must not kill the conversation
            log.exception("tool %s failed", name)
            TOOL_CALLS.labels(name, "error").inc()
            return f"{type(e).__name__}: {e}", True
        TOOL_CALLS.labels(name, "ok").inc()
        if isinstance(result, str | ToolOutput):
            return result, False
        return json.dumps(result, default=str), False
