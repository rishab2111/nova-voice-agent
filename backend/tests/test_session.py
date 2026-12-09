"""End-to-end WebSocket pipeline test with fake STT / LLM / TTS (no network, no model download)."""

import asyncio
import json

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from app.agent.agent import TextDelta, ToolEnd, ToolStart, TurnDone
from app.config import Settings
from app.session import VoiceSession


class FakeSTT:
    ready = True

    async def transcribe(self, pcm: bytes) -> str:
        return "what time is it" if pcm else ""


class FakeTTS:
    name = "fake"

    async def synthesize(self, text: str) -> bytes:
        await asyncio.sleep(0.01)
        return f"MP3:{text}".encode()


class FakeAgent:
    async def run_turn(self, history, text, ctx):
        history.append({"role": "user", "content": text})
        yield TextDelta("Let me check, one moment. ")
        yield ToolStart("get_datetime", {}, "t1")
        yield ToolEnd("get_datetime", "t1", "Tuesday 10:00", False)
        for word in "It is ten in the morning on Tuesday. Anything else?".split(" "):
            yield TextDelta(word + " ")
        history.append({"role": "assistant", "content": "..."})
        yield TurnDone("end_turn")


class SlowAgent:
    async def run_turn(self, history, text, ctx):
        yield TextDelta("This is a long answer that keeps going, ")
        await asyncio.sleep(10)
        yield TextDelta("never reached.")


def make_client(agent) -> TestClient:
    app = FastAPI()

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        await VoiceSession(websocket, Settings(data_dir="."), agent, FakeSTT(), FakeTTS()).run()

    return TestClient(app)


def collect_until(ws, kind: str) -> list[dict]:
    msgs = []
    while True:
        m = json.loads(ws.receive_text())
        msgs.append(m)
        if m["type"] == kind:
            return msgs


def test_voice_turn_pipeline():
    with make_client(FakeAgent()).websocket_connect("/ws") as ws:
        assert json.loads(ws.receive_text())["type"] == "ready"
        ws.send_text(json.dumps({"type": "speech_start"}))
        ws.send_bytes(b"\x00\x01" * 8000)
        ws.send_text(json.dumps({"type": "speech_end"}))
        msgs = collect_until(ws, "turn_end")

    kinds = [m["type"] for m in msgs]
    assert {"m": "transcript", "text": "what time is it"}["text"] in [m.get("text") for m in msgs]
    audio = [m for m in msgs if m["type"] == "audio"]
    # Sentence before the tool call is spoken first, then the rest, in order
    assert [a["seq"] for a in audio] == list(range(len(audio)))
    assert audio[0]["text"] == "Let me check, one moment."
    assert kinds.index("tool") < kinds.index("turn_end")
    metrics = msgs[-1]["metrics"]
    assert {"stt", "llm_first_token", "first_audio"} <= metrics.keys()


def test_barge_in_cancels_turn():
    with make_client(SlowAgent()).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "text", "text": "tell me a story"}))
        collect_until(ws, "audio")
        ws.send_text(json.dumps({"type": "speech_start"}))
        msgs = collect_until(ws, "interrupted")
        assert not any(m["type"] == "turn_end" for m in msgs)
