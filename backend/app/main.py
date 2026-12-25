"""NOVA backend: FastAPI + WebSocket real-time voice agent."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path, PurePath

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

load_dotenv()  # exposes ANTHROPIC_API_KEY from .env to the SDK
load_dotenv("../.env")
if os.environ.get("ANTHROPIC_API_KEY") == "":
    del os.environ["ANTHROPIC_API_KEY"]  # empty key in .env must not shadow an `ant auth login` profile

from app.agent.agent import Agent  # noqa: E402
from app.agent.background import TaskManager, run_subagent  # noqa: E402
from app.agent.router import Router  # noqa: E402
from app.agent.tools import registry  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.integrations import MCPManager  # noqa: E402
from app.memory import FastEmbedder, MemoryStore  # noqa: E402
from app.memory.ingest import chunk_text, extract_text  # noqa: E402
from app.power import disable_background_throttling  # noqa: E402
from app.session import VoiceSession  # noqa: E402
from app.voice.stt import WhisperSTT  # noqa: E402
from app.voice.tts import create_tts  # noqa: E402

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("nova")


def create_memory(s: Settings) -> MemoryStore | None:
    if not s.memory_enabled:
        return None
    try:
        embedder = FastEmbedder(s.embedding_model)
        store = MemoryStore(Path(s.data_dir) / "memory.db", embedder)
        log.info("Memory ready: %d items (%s)", len(store), s.embedding_model)
        return store
    except Exception:
        log.warning("Memory disabled: could not load embeddings", exc_info=True)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    disable_background_throttling()
    stt = WhisperSTT(settings)
    client = anthropic.AsyncAnthropic(max_retries=1)
    mcp = MCPManager.from_file(settings.mcp_config)
    await mcp.start()  # connects in the background; never blocks startup
    agent = Agent(settings, registry, client, mcp=mcp)
    app.state.stt, app.state.agent, app.state.mcp = stt, agent, mcp
    app.state.llm_ok = False

    async def warm_llm() -> None:
        try:
            await agent.prewarm()
            app.state.llm_ok = True
            log.info("Claude API connection warm (model=%s)", settings.llm_model)
        except Exception as e:
            log.warning("Claude API prewarm failed: %s", e)

    # Load Whisper, TTS and embedding models and warm the API connection, all in parallel.
    _, tts, memory, _ = await asyncio.gather(
        asyncio.to_thread(stt.load),
        asyncio.to_thread(create_tts, settings),
        asyncio.to_thread(create_memory, settings),
        warm_llm(),
    )
    app.state.tts, app.state.memory = tts, memory
    # The router reuses the memory embedder (bge-small); without it, keyword cues only.
    app.state.router = Router(memory.embedder if memory is not None else None) if settings.routing else None
    app.state.tasks = (
        TaskManager(
            lambda agent, task, image, progress: run_subagent(client, settings, agent, task, image, progress),
            memory=memory,
            max_running=settings.background_max_running,
            timeout_s=settings.background_timeout_s,
        )
        if settings.background_agents
        else None
    )
    log.info("NOVA ready - tools: %s", ", ".join(registry.names()))
    yield
    if app.state.tasks is not None:
        await app.state.tasks.shutdown()
    await mcp.stop()
    await client.close()
    if memory is not None:
        memory.close()


app = FastAPI(title="NOVA", version="0.6.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health")
async def health() -> dict:
    memory = app.state.memory
    return {
        "status": "ok",
        "stt": {"ready": app.state.stt.ready, "model": settings.stt_model, "device": app.state.stt.device},
        "tts": app.state.tts.name,
        "llm": {"model": settings.llm_model, "reachable": app.state.llm_ok},
        "memory": {"enabled": memory is not None, "items": len(memory) if memory else 0},
        "integrations": {s["name"]: s["status"] for s in app.state.mcp.status()},
    }


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/tools")
async def tools() -> list[dict]:
    schemas = registry.schemas() + app.state.mcp.schemas()
    return [{"name": t["name"], "description": t["description"]} for t in schemas]


# ---------------------------------------------------------------- background agents
@app.get("/api/tasks")
async def list_tasks() -> list[dict]:
    return app.state.tasks.list() if app.state.tasks else []


@app.delete("/api/tasks/{task_id}")
async def cancel_task(task_id: str) -> dict:
    if not app.state.tasks or not await app.state.tasks.cancel(task_id):
        raise HTTPException(404, f"No running task {task_id}")
    return {"cancelled": task_id}


@app.get("/api/route")
async def route(text: str) -> dict:
    """Debug: which specialist would answer this?"""
    if app.state.router is None:
        raise HTTPException(503, "Routing is disabled")
    r = app.state.router.route(text)
    return {"agent": r.agent, "confidence": r.confidence, "method": r.method, "ms": r.ms, "scores": r.scores}


# ---------------------------------------------------------------- MCP integrations
@app.get("/api/integrations")
async def integrations() -> list[dict]:
    return app.state.mcp.status()


@app.post("/api/integrations/{name}/reconnect")
async def reconnect_integration(name: str) -> dict:
    if not await app.state.mcp.reconnect(name):
        raise HTTPException(404, f"No integration named {name}")
    return next(s for s in app.state.mcp.status() if s["name"] == name)


# ---------------------------------------------------------------- memory & documents
def _memory() -> MemoryStore:
    if app.state.memory is None:
        raise HTTPException(503, "Memory is disabled")
    return app.state.memory


@app.get("/api/memories")
async def list_memories() -> list[dict]:
    return _memory().list_memories()


@app.delete("/api/memories/{item_id}")
async def delete_memory(item_id: int) -> dict:
    if not await _memory().delete(item_id=item_id, kind="memory"):
        raise HTTPException(404, "No such memory")
    return {"deleted": item_id}


@app.get("/api/documents")
async def list_documents() -> list[dict]:
    return _memory().list_documents()


@app.post("/api/documents")
async def upload_document(file: UploadFile) -> dict:
    store = _memory()
    name = PurePath(file.filename or "document.txt").name
    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    try:
        text = await asyncio.to_thread(extract_text, name, data)
    except ValueError as e:
        raise HTTPException(415, str(e)) from e
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(422, "No text could be extracted from this file")
    await store.delete(kind="doc", source=name)  # re-upload replaces the old version
    ids = await store.add(chunks, kind="doc", source=name)
    log.info("Indexed %s: %d chunks", name, len(ids))
    return {"name": name, "chunks": len(ids), "characters": len(text)}


@app.delete("/api/documents/{name}")
async def delete_document(name: str) -> dict:
    if not await _memory().delete(kind="doc", source=name):
        raise HTTPException(404, "No such document")
    return {"deleted": name}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    session = VoiceSession(
        ws,
        settings,
        app.state.agent,
        app.state.stt,
        app.state.tts,
        app.state.memory,
        router=app.state.router,
        tasks=app.state.tasks,
    )
    await session.run()
