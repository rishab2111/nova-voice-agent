"""Hand long jobs to background sub-agents (app/agent/background.py)."""

import asyncio
from typing import Literal

from pydantic import BaseModel, Field

from app.agent.tools.builtin import registry
from app.agent.tools.registry import ToolContext
from app.config import get_settings


class DelegateArgs(BaseModel):
    agent: Literal["research", "coding"] = Field(description="Which background specialist runs the task.")
    task: str = Field(
        min_length=5,
        max_length=3000,
        description="A self-contained brief: the background agent cannot see this conversation, so include "
        "every name, constraint and detail it needs.",
    )
    include_screen: bool = Field(False, description="Attach a screenshot of the user's screen to the brief.")


@registry.tool(
    "delegate_task",
    "Start a background agent for a long job (multi-source research, a report, diagnosing code with docs). "
    "It runs while you keep talking and NOVA announces the result when it's done; the full report is saved "
    "to memory. Answer quick questions yourself instead.",
    DelegateArgs,
)
async def delegate_task(args: DelegateArgs, ctx: ToolContext) -> str:
    if ctx.tasks is None:
        raise RuntimeError("Background agents are not available.")
    image = None
    if args.include_screen:
        from app.vision import screen

        s = get_settings()
        if s.vision_enabled:
            cap = await asyncio.to_thread(screen.capture, "screen", 1, s.vision_max_edge)
            image = cap.image_block()
    t = ctx.tasks.start(args.agent, args.task, image)
    return (
        f"Started background {args.agent} task #{t.id}. Tell the user in one short sentence that you'll let "
        "them know when it's ready. Don't wait for it."
    )


class NoArgs(BaseModel):
    pass


@registry.tool(
    "list_background_tasks", "Check the status of background tasks: running, done or failed.", NoArgs
)
async def list_background_tasks(_: NoArgs, ctx: ToolContext) -> list[dict]:
    if ctx.tasks is None:
        return []
    return [
        {k: t[k] for k in ("id", "agent", "task", "status", "seconds", "searches", "summary", "error")}
        for t in ctx.tasks.list()[:10]
    ]


class CancelArgs(BaseModel):
    task_id: str = Field(description="The id of the background task to cancel.")


@registry.tool("cancel_background_task", "Stop a running background task.", CancelArgs)
async def cancel_background_task(args: CancelArgs, ctx: ToolContext) -> str:
    if ctx.tasks is None or not await ctx.tasks.cancel(args.task_id):
        return f"No running task with id {args.task_id}."
    return f"Cancelled task {args.task_id}."
