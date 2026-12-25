"""End-to-end WebSocket pipeline test with fake STT / LLM / TTS (no network, no model download)."""

import asyncio
import json
import time

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from app.agent.agent import TextDelta, ToolEnd, ToolStart, TurnDone
from app.config import Settings
from app.session import VoiceSession


class FakeSTT:
    ready = True

    async def transcribe(self, pcm: bytes) -> str:
        if pcm.startswith(b"SAY:"):  # lets tests choose what was "heard"
            return pcm[4:].split(b"\0")[0].decode()  # NUL padding = silence
        return "what time is it" if pcm else ""


class FakeTTS:
    name = "fake"

    async def synthesize(self, text: str) -> bytes:
        await asyncio.sleep(0.01)
        return f"MP3:{text}".encode()


class FakeAgent:
    def __init__(self):
        self.calls: list[tuple[str, str | None]] = []
        self.tool_gate_open: list[bool] = []  # was the gate open when the tool would run?
        self.notes: list[str | None] = []

    async def run_turn(self, history, text, ctx, memory_context=None, tool_gate=None, agent_note=None):
        self.calls.append((text, memory_context))
        self.notes.append(agent_note)
        history.append({"role": "user", "content": text})
        yield TextDelta("Let me check, one moment. ")
        if tool_gate is not None:
            self.tool_gate_open.append(tool_gate.is_set())
            await tool_gate.wait()
        yield ToolStart("get_datetime", {}, "t1")
        yield ToolEnd("get_datetime", "t1", "Tuesday 10:00", False)
        for word in "It is ten in the morning on Tuesday. Anything else?".split(" "):
            yield TextDelta(word + " ")
        history.append({"role": "assistant", "content": "..."})
        yield TurnDone("end_turn")


class SlowAgent:
    async def run_turn(self, history, text, ctx, memory_context=None, tool_gate=None, agent_note=None):
        yield TextDelta("This is a long answer that keeps going, ")
        await asyncio.sleep(10)
        yield TextDelta("never reached.")


def make_client(agent, memory=None, router=None, tasks=None) -> TestClient:
    app = FastAPI()

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        settings = Settings(data_dir=".", followup_seconds=8)
        await VoiceSession(websocket, settings, agent, FakeSTT(), FakeTTS(), memory, router, tasks).run()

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


def say(ws, heard: str) -> None:
    ws.send_text(json.dumps({"type": "speech_start"}))
    ws.send_bytes(b"SAY:" + heard.encode())
    ws.send_text(json.dumps({"type": "speech_end"}))


def test_wake_word_gates_commands_then_follow_up_is_free():
    agent = FakeAgent()
    with make_client(agent).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "config", "wake_word": True}))
        assert collect_until(ws, "wake")[-1]["enabled"] is True

        say(ws, "so anyway I told him the price")
        assert collect_until(ws, "ignored")[-1]["text"] == "so anyway I told him the price"

        say(ws, "Hey Nova, what time is it?")
        msgs = collect_until(ws, "turn_end")
        assert [m["text"] for m in msgs if m["type"] == "transcript"] == ["What time is it?"]

        say(ws, "and what day is it")  # inside the follow-up window: no wake word needed
        msgs = collect_until(ws, "turn_end")
        assert agent.calls[-1][0] == "and what day is it"


def test_bare_wake_word_answers_instantly_without_llm():
    agent = FakeAgent()
    with make_client(agent).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "config", "wake_word": True}))
        collect_until(ws, "wake")
        say(ws, "Hey Nova")
        msgs = collect_until(ws, "turn_end")
        assert [m["text"] for m in msgs if m["type"] == "audio"] == ["Yes?"]
        assert agent.calls == []


def test_relevant_memories_are_recalled_into_the_turn(tmp_path):
    from app.memory import HashEmbedder, MemoryStore

    store = MemoryStore(tmp_path / "m.db", HashEmbedder())
    asyncio.run(store.add(["The user's exam is on Friday at 9am"], "memory", "chat"))
    agent = FakeAgent()
    with make_client(agent, store).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "text", "text": "when is the exam on friday"}))
        msgs = collect_until(ws, "turn_end")
    assert any(m["type"] == "recall" for m in msgs)
    assert "Friday at 9am" in agent.calls[0][1]
    assert "recall" in msgs[-1]["metrics"]


# ---------------------------------------------------------------- Phase 4: speculation + partials
PAD = b"\0" * 12_000  # ~375 ms of "audio"


def test_speculative_turn_commits_at_endpoint():
    agent = FakeAgent()
    with make_client(agent).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "speech_start"}))
        ws.send_bytes(b"SAY:what time is it" + PAD)
        ws.send_text(json.dumps({"type": "pause"}))
        time.sleep(0.3)  # Claude starts while the endpoint wait is still running...
        assert agent.calls == [("what time is it", None)]
        assert agent.tool_gate_open == [False]  # ...but no tool may run before commit
        ws.send_text(json.dumps({"type": "speech_end"}))
        msgs = collect_until(ws, "turn_end")

    assert len(agent.calls) == 1  # the speculative run was adopted, not repeated
    assert [m["text"] for m in msgs if m["type"] == "transcript"] == ["what time is it"]
    assert msgs[-1]["metrics"].get("speculative") == 1.0
    assert [m["text"] for m in msgs if m["type"] == "audio"][0] == "Let me check, one moment."
    assert any(m["type"] == "tool" for m in msgs)


def test_resumed_speech_discards_the_guess():
    agent = FakeAgent()
    with make_client(agent).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "speech_start"}))
        ws.send_bytes(b"SAY:what time is it" + PAD)
        ws.send_text(json.dumps({"type": "pause"}))
        time.sleep(0.3)
        ws.send_text(json.dumps({"type": "resume"}))  # the user kept talking
        ws.send_bytes(PAD)
        ws.send_text(json.dumps({"type": "speech_end"}))
        msgs = collect_until(ws, "turn_end")

    assert len(agent.calls) == 2  # stale guess cancelled, real turn ran fresh
    assert "speculative" not in msgs[-1]["metrics"]
    assert agent.tool_gate_open == [False]  # the cancelled guess never reached a tool


def test_pause_without_wake_word_does_not_call_the_llm():
    agent = FakeAgent()
    with make_client(agent).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "config", "wake_word": True}))
        collect_until(ws, "wake")
        ws.send_text(json.dumps({"type": "speech_start"}))
        ws.send_bytes(b"SAY:so anyway the price was fine" + PAD)
        ws.send_text(json.dumps({"type": "pause"}))
        time.sleep(0.2)
        ws.send_text(json.dumps({"type": "speech_end"}))
        assert collect_until(ws, "ignored")[-1]["text"] == "so anyway the price was fine"
    assert agent.calls == []


def test_live_partial_transcripts_while_speaking():
    with make_client(FakeAgent()).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "speech_start"}))
        ws.send_bytes(b"SAY:remind me to call mom" + PAD * 2)  # > 600 ms
        partial = collect_until(ws, "partial")[-1]
        assert partial["text"] == "remind me to call mom"
        ws.send_text(json.dumps({"type": "speech_end"}))
        collect_until(ws, "turn_end")


# ---------------------------------------------------------------- Phase 6: specialists + background agents
def test_router_picks_a_specialist_for_each_turn():
    from app.agent.router import Router
    from app.agent.specialists import SPECIALISTS

    agent = FakeAgent()
    with make_client(agent, router=Router(None)).websocket_connect("/ws") as ws:
        ws.receive_text()
        say(ws, "open youtube please")
        msgs = collect_until(ws, "turn_end")
    route = next(m for m in msgs if m["type"] == "route")
    assert (route["agent"], route["label"]) == ("system", "System")
    assert agent.notes == [SPECIALISTS["system"].instructions]
    assert "route_ms" in msgs[-1]["metrics"]


class DelegatingAgent:
    async def run_turn(self, history, text, ctx, memory_context=None, tool_gate=None, agent_note=None):
        ctx.tasks.start("research", text)
        yield TextDelta("On it, I'll report back.")
        yield TurnDone("end_turn")


def test_background_task_result_is_announced():
    from app.agent.background import SubResult, TaskManager

    async def runner(agent, task, image, progress):
        progress("search")
        await asyncio.sleep(0.05)
        return SubResult("Laptop A wins on battery life.", "# Report")

    tasks = TaskManager(runner)
    with make_client(DelegatingAgent(), tasks=tasks).websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "text", "text": "research student laptops"}))
        msgs = collect_until(ws, "notification")
        audio = json.loads(ws.receive_text())
    updates = [m["task"]["status"] for m in msgs if m["type"] == "task_update"]
    assert updates[0] == "running" and updates[-1] == "done"
    assert msgs[-1]["text"] == "Your research is ready. Laptop A wins on battery life."
    assert audio["type"] == "audio" and audio["turn_id"].startswith("task-")


@pytest.mark.parametrize("bad", ["{oops", "[1,2]", "5", "{}", json.dumps({"type": "text", "text": None})])
def test_malformed_messages_are_ignored(bad):
    with make_client(FakeAgent()).websocket_connect("/ws") as ws:
        collect_until(ws, "ready")
        ws.send_text(bad)
        ws.send_text(json.dumps({"type": "config"}))
        assert [m["type"] for m in collect_until(ws, "wake")] == ["wake"]  # still connected, no turn started


async def test_odd_length_audio_is_accepted():
    from app.voice.stt import WhisperSTT

    stt = WhisperSTT(Settings())
    stt._transcribe_sync = lambda audio: f"{audio.size} samples"
    assert await stt.transcribe(b"\x00" * 16001) == "8000 samples"


class CheckingAgent:
    async def run_turn(self, history, text, ctx, memory_context=None, tool_gate=None, agent_note=None):
        yield TextDelta("Let me check.")
        yield ToolStart("system_status", {}, "t1")
        yield ToolEnd("system_status", "t1", "{}", False)
        yield TextDelta("All")
        yield TextDelta(" good.")
        yield TurnDone("end_turn")


def test_text_around_a_tool_call_is_separated():
    with make_client(CheckingAgent()).websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "text", "text": "status?"}))
        msgs = collect_until(ws, "turn_end")
    assert "".join(m["text"] for m in msgs if m["type"] == "assistant_delta") == "Let me check. All good."
