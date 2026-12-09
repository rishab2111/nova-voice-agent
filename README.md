# NOVA: a real-time, low-latency AI voice agent

NOVA is a Jarvis-style voice assistant you talk to like a person. It listens continuously, answers out loud in under a couple of seconds, lets you interrupt it mid-sentence, and acts on your computer through tools: opening apps and websites, controlling media, setting timers, searching the web and remembering facts.

The architecture is built around one number: **time from when you stop talking to when you hear the answer.**

```
 Browser (Next.js)                         Backend (FastAPI, asyncio)
┌──────────────────────────┐   WebSocket  ┌────────────────────────────────────────────────────┐
│ Mic → AudioWorklet 16kHz │──PCM frames─▶│ buffer ─▶ faster-whisper (int8) ──text──┐          │
│ Adaptive VAD + barge-in  │──control────▶│                                        ▼          │
│                          │              │        Claude agent loop (streaming, tool use)      │
│ Gapless clip scheduler   │◀──audio──────│  tokens ─▶ sentence chunker ─▶ Kokoro TTS (ONNX)    │
│ Orb · transcript · HUD   │◀──events─────│  tools: apps · web · media · timers · notes · search│
└──────────────────────────┘              │  Prometheus /metrics · per-turn latency breakdown  │
                                          └────────────────────────────────────────────────────┘
```

## Why it's fast

| Technique | Where | Effect |
|---|---|---|
| **Streaming audio up while you speak** | `lib/voice-client.ts` | STT starts the instant you stop, with no upload wait |
| **Client-side endpointing** (adaptive-noise-floor VAD, 300 ms pre-roll) | `lib/vad.ts` | No server round trip to detect silence; first syllables aren't clipped |
| **Local Whisper, greedy decode, warmed at boot** | `app/voice/stt.py` | ~330 ms for a 2–3 s utterance on a laptop CPU |
| **Token streaming → sentence chunker** | `app/voice/chunker.py` | TTS starts on the *first clause* while the LLM is still writing |
| **Local neural TTS (Kokoro-82M on ONNX Runtime)** | `app/voice/tts.py` | ~0.6 s per sentence vs 1.8–4.5 s for a cloud TTS (measured) |
| **Pipelined synthesis + ordered gapless playback** | `session.py`, `voice-client.ts` | Sentence *n+1* is synthesised while sentence *n* plays |
| **"Say something before a tool call" prompting** | `app/agent/prompts.py` | The user hears "Opening it now" before the tool even runs |
| **Connection prewarm, prompt caching, low effort** | `app/agent/agent.py` | No TLS handshake on turn 1; cached system + tools prefix |
| **ORT thread-spinning disabled** | `app/voice/tts.py` | Stopped TTS threads stealing CPU from Whisper (STT went from 471 to 328 ms) |
| **Instant barge-in** | VAD → `speech_start` → task cancel | Talking over NOVA stops audio and cancels the LLM, tools and TTS |

### Measured (Windows laptop, CPU only, `python -m scripts.bench_voice`)

| Stage | p50 | p90 |
|---|---|---|
| Speech → text (Whisper base.en, int8) | **328 ms** | 337 ms |
| Sentence → audio (Kokoro int8) | **631 ms** | 714 ms |
| Sentence → audio (edge-tts, cloud), for comparison | 1790 ms | 4572 ms |

Speech recognition was 100% accurate on the benchmark phrases. End-to-end "you stop → NOVA speaks" is shown live in the UI's latency panel (p50/p90, split into STT / LLM first token / TTS) and exported as Prometheus histograms at `/metrics`.

## Features

- 🎙 **Hands-free conversation**: no push-to-talk; voice activity detection with a tunable end-of-speech wait
- ✋ **Barge-in**: interrupt at any time; conversation history stays valid
- 🧠 **Claude agent** with parallel tool calls, server-side **web search**, refusal fallbacks and prompt caching
- 🛠 **Typed tool registry**: Pydantic models become strict JSON schemas, and every model-supplied input is validated before it runs
- 💻 **PC control**: open apps and websites, media/volume keys, system status (CPU, RAM, battery)
- ⏰ **Timers** that announce themselves out loud; 📝 **notes** for long-term memory
- 📊 **Observability**: per-turn latency breakdown in the UI, Prometheus metrics, structured logs
- 🧪 **Tests**: chunker, tool validation and safety, history repair after interruption, and a full WebSocket pipeline test with fakes
- 🐳 **Docker Compose** + **GitHub Actions CI** (lint, format, tests, type-check, build)

## Quick start (Windows / macOS / Linux)

**Requirements:** Python 3.11+, Node 20+, a Claude API key.

```powershell
# 1. Config
copy .env.example .env          # then set ANTHROPIC_API_KEY (or run `ant auth login`)

# 2. Backend
cd backend
py -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m scripts.download_models      # Kokoro voice (~120 MB)
.venv\Scripts\python -m uvicorn app.main:app --port 8000

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev                     # open http://localhost:3000, click the mic and talk
```

Try: *"Open YouTube"* · *"Set a one minute timer for tea"* · *"How's my battery?"* · *"What's the latest news on AI?"* · *"Remember that my exam is on Friday"* · *"Turn the volume down"*.

**Useful scripts** (from `backend/`):

| Command | What it does |
|---|---|
| `python -m scripts.bench_voice` | Benchmarks STT and TTS latency (p50/p90) |
| `python -m scripts.e2e_probe "open youtube"` | Speaks to a running server over WebSocket and prints a timed event log |
| `pytest -q` / `ruff check .` | Tests / lint |

> **GPU:** set `NOVA_STT_DEVICE=cuda` after installing the CUDA 12 cuBLAS and cuDNN 9 runtime. If they're missing, NOVA falls back to CPU automatically.
>
> **Windows note:** keep the project in a short path (e.g. `C:\dev\nova`). ONNX Runtime fails to load its DLL from very long paths.

## Project layout

```
backend/
  app/
    main.py            FastAPI app, lifespan warm-up, /health, /metrics, /ws
    session.py         Per-connection pipeline: STT → agent → chunker → TTS, barge-in
    agent/agent.py     Streaming Claude tool-use loop (async generator of events)
    agent/prompts.py   Voice-first system prompt (byte-stable for caching)
    agent/tools/       Typed tool registry + built-in tools
    voice/             stt.py (faster-whisper) · tts.py (Kokoro / edge) · chunker.py
    metrics.py         Turn timers + Prometheus histograms
  tests/               pytest suite
  scripts/             bench_voice · e2e_probe · download_models
frontend/
  app/page.tsx         Dashboard
  lib/voice-client.ts  WebSocket, mic capture, VAD, gapless playback, barge-in
  lib/vad.ts           Adaptive energy VAD
  public/mic-processor.js  AudioWorklet (16 kHz PCM frames + RMS)
  components/          Orb (canvas, audio-reactive) · Transcript · ToolLog · LatencyPanel
```

## WebSocket protocol

| Direction | Message |
|---|---|
| client → server | binary PCM16 frames (16 kHz mono, 20 ms) · `speech_start` · `speech_end` · `text` · `interrupt` · `reset` |
| server → client | `ready` · `state` · `transcript` · `assistant_delta` · `audio` (seq-ordered clips) · `tool` (start/end) · `turn_end` (latency metrics) · `interrupted` · `notification` · `error` |

## Roadmap

- [ ] Wake word ("Hey Nova") with openWakeWord
- [ ] Streaming STT partials, to start the LLM speculatively before you finish
- [ ] RAG memory: pgvector, chat with your documents
- [ ] MCP client, to plug in Gmail, Calendar, GitHub and Spotify as MCP servers
- [ ] Vision: "what's on my screen?" via screenshots
- [ ] Multi-agent routing (research / coding / system agents)
- [ ] Desktop app (Tauri) with tray and global hotkey
- [ ] Eval suite: task-success rate over scripted voice tasks
