"""Long-term memory tools backed by the hybrid RAG store."""

from typing import Literal

from pydantic import BaseModel, Field

from app.agent.tools.builtin import registry
from app.agent.tools.registry import ToolContext


def _store(ctx: ToolContext):
    if ctx.memory is None:
        raise RuntimeError("Memory is not available")
    return ctx.memory


class RememberArgs(BaseModel):
    fact: str = Field(
        description="One self-contained fact in third person, e.g. 'The user's exam is on Friday 12 Dec.'"
    )


@registry.tool(
    "remember",
    "Save a durable fact or preference about the user to long-term memory. Use when the user asks you to "
    "remember something, or shares a lasting personal detail (name, preferences, plans, people).",
    RememberArgs,
)
async def remember(args: RememberArgs, ctx: ToolContext) -> str:
    store = _store(ctx)
    # Avoid storing near-duplicates
    dupes = [h for h in await store.search(args.fact, k=1, kind="memory") if h.similarity > 0.93]
    if dupes:
        return f"Already remembered (memory #{dupes[0].id})."
    [item_id] = await store.add([args.fact], kind="memory", source="conversation")
    return f"Saved as memory #{item_id}."


class SearchArgs(BaseModel):
    query: str = Field(description="What to look for, in natural language.")
    scope: Literal["all", "memories", "documents"] = Field(
        description="'memories' = facts about the user, 'documents' = uploaded files, 'all' = both."
    )


@registry.tool(
    "search_memory",
    "Search long-term memory (saved facts) and the user's uploaded documents. Relevant memories are "
    "already added to each message automatically; use this for documents or for a deeper look.",
    SearchArgs,
)
async def search_memory(args: SearchArgs, ctx: ToolContext) -> list[dict] | str:
    kind = {"all": None, "memories": "memory", "documents": "doc"}[args.scope]
    hits = await _store(ctx).search(args.query, k=6, kind=kind)
    return [h.as_dict() for h in hits] or "Nothing relevant found."


class ForgetArgs(BaseModel):
    memory_id: int = Field(description="The id of the memory to delete, from search results.")


@registry.tool(
    "forget_memory", "Delete one saved memory by id when the user asks you to forget it.", ForgetArgs
)
async def forget_memory(args: ForgetArgs, ctx: ToolContext) -> str:
    n = await _store(ctx).delete(item_id=args.memory_id, kind="memory")
    return "Forgotten." if n else f"No memory with id {args.memory_id}."
