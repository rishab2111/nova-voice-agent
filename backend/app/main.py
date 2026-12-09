"""NOVA backend: FastAPI + WebSocket real-time voice agent."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

load_dotenv()  # exposes ANTHROPIC_API_KEY from .env to the SDK
load_dotenv("../.env")
if os.environ.get("ANTHROPIC_API_KEY") == "":
    del os.environ["ANTHROPIC_API_KEY"]  # empty key in .env must not shadow an `ant auth login` profile

from app.agent.agent import Agent  # noqa: E402
from app.agent.tools import registry  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.session import VoiceSession  # noqa: E402
from app.voice.stt import WhisperSTT  # noqa: E402
from app.voice.tts import create_tts  # noqa: E402

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("nova")


@asynccontextmanager
async def lifespan(app: FastAPI):
    stt = WhisperSTT(settings)
    client = anthropic.AsyncAnthropic(max_retries=1)
    agent = Agent(settings, registry, client)
    app.state.stt, app.state.agent = stt, agent
    app.state.llm_ok = False

    async def warm_llm() -> None:
        try:
            await agent.prewarm()
            app.state.llm_ok = True
            log.info("Claude API connection warm (model=%s)", settings.llm_model)
        except Exception as e:
            log.warning("Claude API prewarm failed: %s", e)

    # Load Whisper + TTS models and warm the API connection, all in parallel.
    _, tts, _ = await asyncio.gather(
        asyncio.to_thread(stt.load), asyncio.to_thread(create_tts, settings), warm_llm()
    )
    app.state.tts = tts
    log.info("NOVA ready - tools: %s", ", ".join(registry.names()))
    yield
    await client.close()


app = FastAPI(title="NOVA", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "stt": {"ready": app.state.stt.ready, "model": settings.stt_model, "device": app.state.stt.device},
        "tts": app.state.tts.name,
        "llm": {"model": settings.llm_model, "reachable": app.state.llm_ok},
    }


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/tools")
async def tools() -> list[dict]:
    return [{"name": t["name"], "description": t["description"]} for t in registry.schemas()]


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    session = VoiceSession(ws, settings, app.state.agent, app.state.stt, app.state.tts)
    await session.run()
