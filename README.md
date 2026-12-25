# NOVA: a real-time, low-latency AI voice agent

NOVA is a Jarvis-style voice assistant you talk to like a person. It listens continuously, answers out loud in under a couple of seconds, lets you interrupt it mid-sentence, and acts on your computer through tools: opening apps and websites, controlling media, setting timers, searching the web and remembering facts.

The architecture is built around one number: **time from when you stop talking to when you hear the answer.**

```
 Browser (Next.js)                         Backend (FastAPI, asyncio)
┌──────────────────────────┐   WebSocket  ┌────────────────────────────────────────────────────┐
│ Mic → AudioWorklet 16kHz │──PCM frames─▶│ buffer ─▶ faster-whisper (int8) ─▶ wake gate        │
│ Adaptive VAD + barge-in  │──control────▶│                                        ▼            │
│                          │              │  hybrid RAG recall (bge-small + BM25, ~10 ms)        │
│                          │              │                                        ▼            │
│                          │              │        Claude agent loop (streaming, tool use)       │
│ Gapless clip scheduler   │◀──audio──────│  tokens ─▶ sentence chunker ─▶ Kokoro TTS (ONNX)     │
│ Orb · transcript · HUD   │◀──events─────│  tools: built-ins + any MCP server (stdio / HTTP)    │
│ Memory panel (upload)    │──REST───────▶│  /api/documents · /api/memories (SQLite + FTS5)      │
└──────────────────────────┘              │  Prometheus /metrics · per-turn latency breakdown    │
                                          └──────────────────────────────────────────────────────┘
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
| **Speculative turns** (pause → transcribe + start Claude before the endpoint) | `session.py`, `lib/vad.ts` | STT and the LLM request overlap the 550 ms end-of-speech wait: endpoint → transcript went from **353 ms to 3 ms** |
| **Live partial transcripts** on a second Whisper worker | `session.py`, `voice/stt.py` | Captions while you talk, without delaying the pass you're waiting for |
| **Instant barge-in** | VAD → `speech_start` → task cancel | Talking over NOVA stops audio and cancels the LLM, tools and TTS |

### Measured (Windows laptop, CPU only, `python -m scripts.bench_voice`)

| Stage | p50 | p90 |
|---|---|---|
| Speech → text (Whisper base.en, int8) | **328 ms** | 337 ms |
| Sentence → audio (Kokoro int8) | **631 ms** | 714 ms |
| Sentence → audio (edge-tts, cloud), for comparison | 1790 ms | 4572 ms |
| Endpoint → transcript, baseline (`python -m scripts.bench_speculation`) | 353 ms | 454 ms |
| Endpoint → transcript, **speculative** | **3 ms** | 25 ms |

Speech recognition was 100% accurate on the benchmark phrases. End-to-end "you stop → NOVA speaks" is shown live in the UI's latency panel (p50/p90, split into STT / memory recall / LLM first token / TTS) and exported as Prometheus histograms at `/metrics`.

Two things keep it fast outside a benchmark (first audio p50 on a laptop **running on battery**, with a scripted LLM so only NOVA's own time counts; 6 runs each, before and after both changes):

| | Before | After |
|---|---|---|
| Plain reply | 5.0 s | **1.0 s** |
| Reply right after interrupting NOVA | 10.3 s | **1.2 s** |

- **No background throttling.** On battery, Windows 11 moves windowless programs onto low-power cores, which made speech synthesis about 4x slower. NOVA opts out at startup (`app/power.py`).
- **Interrupting aborts speech synthesis mid-sentence.** The ONNX inference itself is stopped, so the next reply doesn't wait behind audio nobody will hear.

## Speculative turns (Phase 4)

A voice agent has to wait for silence before it knows you're done, which is the 550 ms "endpoint wait". NOVA doesn't sit idle during it:

1. **Live captions.** While you talk, a second Whisper worker transcribes the audio so far every ~600 ms and streams `partial` captions to the UI.
2. **Pause → guess.** After 200 ms of quiet, the browser VAD sends `pause`. The server transcribes the utterance, runs the wake-word gate and memory recall, and **starts the Claude request on a copy of the conversation**. Streamed tokens are buffered.
3. **Endpoint → commit.** If the endpoint fires with no new speech, everything after the pause was silence, so the pause transcript *is* the final one. The turn is committed instantly: the buffered tokens go straight to TTS and the branch becomes the real history.
4. **Resume → discard.** If you keep talking, the client sends `resume`. The guess is cancelled and the normal path runs on the full utterance.

**Safety:** a speculative turn can stream text, but **no local tool runs until commit** (`tool_gate` in `agent.py`). An action you never finished asking for can't fire. Approvals for guarded MCP tools are also only checked at commit. Tests cover adoption, discard on resume, the tool gate and wake-word interaction.

Measured with real speech played in real time (`scripts/bench_speculation.py`, 5 phrases, CPU): **endpoint → transcript 353 ms → 3 ms (median)**, identical transcripts. The Claude request is already in flight before the endpoint, so its first-token time overlaps the wait too. Speculation costs an extra (cancelled) API call only when you pause mid-sentence and carry on. Turn it off with `NOVA_SPECULATIVE=false`.

## Desktop app: tray + global push-to-talk (Phase 7)

A native shell built with **Tauri 2 (Rust)** around the same UI. The Windows installer is **1.4 MB** (the app itself 3.5 MB) instead of an Electron-sized 100 MB+, because it uses the WebView2 runtime that ships with the OS.

- **Global hold-to-talk hotkey** (`Ctrl+Alt+Space`; set `NOVA_HOTKEY` to change it) works from any app. Windows allows one owner per key combination, so if another app already holds it, NOVA falls back to `Ctrl+Shift+Space`, then `Ctrl+Alt+N`, and the UI shows which one it got. The hotkey works even when NOVA's window is hidden. Press and release arrive from Rust as events. Releasing the key ends the utterance at once, so push-to-talk skips the end-of-speech silence wait altogether. Pressing it while NOVA is talking cuts NOVA off.
- **System tray:** left-click shows or hides the window. The menu toggles the hands-free mic, stops speech, or quits. The tooltip follows the agent ("NOVA · listening…").
- **Close to tray** and **single instance:** launching it again focuses the running window. `nova-desktop --quit` makes the running app quit cleanly, the same as the tray's Quit.
- **No microphone prompt:** the app grants the microphone, and only the microphone, to its own WebView2 window, so the first push-to-talk doesn't stop at an "Allow microphone?" dialog.
- **Backend launcher:** if nothing is listening on `:8000`, the app starts the Python backend from its venv (`NOVA_BACKEND_DIR`, or the repo's `backend/` in dev builds). It logs to the app log folder and kills the whole process tree on quit. A backend that's already running (Docker, a terminal) is used as is.
- The browser build is unchanged. The Tauri API loads lazily, only inside the shell.

```powershell
cd frontend
npm run desktop          # dev: hot-reloading UI inside the native window
npm run desktop:build    # release: static export + installer in src-tauri/target/release/bundle/
```

Building locally needs Rust and, on Windows, the MSVC C++ Build Tools. CI's `desktop` job runs `cargo fmt`, `clippy -D warnings` and `cargo test` on a Windows runner, builds the NSIS installer, and uploads it as a downloadable artifact.

## Eval suite: task success over scripted voice tasks (Phase 8)

A voice agent needs a number you can trust before and after every change. `backend/evals/`
holds **40 scripted voice tasks** that NOVA runs through its **real** pipeline, end to end.
The cases cover:
- opening apps and sites, media keys, timers, battery;
- memory and your documents;
- web research, and background research and coding;
- "what's on my screen?";
- an MCP to-do list behind the confirmation guardrail;
- refusals and an on-screen prompt injection;
- disfluent speech, ambiguous requests and follow-up turns.

```
user line ─▶ Kokoro TTS (a different voice) ─▶ 16 kHz mic audio ─▶ VoiceSession: Whisper ─▶ router ─▶ recall ─▶ Claude ─▶ tools
                                                                       graders ◀── tool calls · spoken reply · end state · latency
```

- **Real**: the session, Whisper, router, memory, agent loop, guardrail, an MCP server over stdio, and background tasks.
  **Sandboxed**: opening apps and sites, media keys, timers, system stats and screenshots are recorded or faked, so an
  eval never touches your PC. Tool schemas stay identical to production.
- **Graded on what happened, not on wording.** A case passes when:
  - the right tools ran with the right arguments (nothing forbidden);
  - the reply is speakable (no markdown, at most 60 words, required facts present);
  - memory and the to-do list end in the right state (e.g. nothing deleted before you said yes);
  - **an LLM judge** (`claude-haiku-5-5`, structured output, a different model from the one under test) agrees
    with the case's one-line criterion.
- **Reported**:
  - task success with a 95% CI, and **pass^3** (all 3 repeats pass: reliability, not luck);
  - success per category;
  - speech-recognition **WER**;
  - p50/p90 latency per stage;
  - tokens and $ cost for NOVA and the judge separately.

  Results use the `results.jsonl` + `traces/` layout from the claude-api skill's eval guide, which renders to an HTML report.
- **Trustworthy by construction**:
  - free self-checks run each case's reference answer through the real pipeline (**100%**, 40/40)
    and a silent NOVA (**0%**);
  - API errors and timeouts go to `errors.jsonl`, never scored as fails;
  - every case has a hard time limit;
  - interrupted runs resume;
  - live runs refuse to start until you approve a hash of the eval code;
  - CI runs both self-checks (typed-text mode) on every push.
- The first self-check run found a real issue. The guardrail asked "shall I go ahead?" before *adding* a to-do.
  Now only actions that destroy, overwrite, spend or send ask first.

```powershell
cd backend
python -m evals.run_eval --mode oracle      # free self-check (~100%)
python -m evals.run_eval --approve-harness  # once, after reviewing evals/
python -m evals.run_eval                    # live: needs `ant auth login` or ANTHROPIC_API_KEY (billed)
```

Measured on this laptop (CPU only), voice path: STT p50 **464 ms**, router p50 **3.7 ms**, WER **2.7%**.
See [`backend/evals/README.md`](backend/evals/README.md) for every flag, and [`TASKS.md`](backend/evals/TASKS.md) for the cases.

## Specialist agents and background sub-agents (Phase 6)

```
 utterance ─▶ router (bge-small + cues, ~4 ms) ─▶ specialist note ─▶ voice agent (one model, tools, effort)
                                                                         │ delegate_task
                                                                         ▼
                            background sub-agents (own context, web search + fetch, adaptive thinking, effort high)
                                     │ done                                          │
                                     ▼                                               ▼
                         spoken summary when the user is quiet           full report indexed into RAG memory
```

**Routing without an extra LLM call.** An LLM router would add a model round trip before NOVA could start answering. Instead the utterance is embedded locally with the same bge-small model the memory uses and compared with example utterances for each specialist, and a few keyword cues break near-ties.

| Router eval (`python -m scripts.eval_router`) | Result |
|---|---|
| Held-out accuracy (60 utterances, none in the examples) | **86.7%** (52/60) |
| Latency | **4.2 ms p50** |
| Keyword-cues-only fallback (no embedder) | 56.7% |

The two parameters (cue bonus, minimum score) were picked by **leave-one-out cross-validation over the router's own examples** (95.1% LOO), never on the held-out set. A misroute is cheap: every specialist can still use every tool. The route changes the turn's guidance, not its capabilities.

**Specialists without breaking the prompt cache.** Changing the system prompt, tool list or effort between requests invalidates Claude's prompt cache. So all foreground specialists share one model, one tool list and one effort setting. The routed specialist's instructions are appended after the user turn as a **mid-conversation `role: "system"` message**, which leaves the cached prefix byte-identical. Models without that feature return a 400; NOVA then falls back to an in-turn note automatically, and a test covers it.

**Background sub-agents** (`delegate_task`) handle research and coding jobs too long for a voice turn. Each is a separate Claude conversation with its own system prompt, server-side **web search + web fetch**, adaptive thinking and `effort: high`. The voice loop can't afford that, but a background job can. Features:
- runs concurrently (max 3), with progress (searches, pages fetched) streamed to a *Background agents* panel, cancel buttons, a 5-minute timeout, and `pause_turn` continuation;
- **spoken summary** when it's done, held until neither the user nor NOVA is speaking;
- the **full report is indexed into long-term memory**, so "what did that research say about battery life?" is answered by the normal recall path;
- local tools stay behind the speculative-turn gate, so `delegate_task` never fires from a guess.

## Vision: "what's on my screen?" (Phase 5)

Ask *"what does this error mean?"*, *"summarise this page"* or *"which button do I click?"* and NOVA calls `look_at_screen`. It captures the whole monitor or just the **active window** (Win32 foreground window, DPI-aware), downsizes it and passes the image to Claude inside the tool result.

| Step | Time (2560×1600 screen, CPU) |
|---|---|
| Grab framebuffer (mss) | ~40–90 ms |
| Resize to 1920 px + JPEG encode + UI thumbnail | ~60–120 ms |
| **Whole tool** | **160–220 ms**, 120–280 KB, ~2.9k image tokens |

- **Resolution is a latency and cost knob.** Opus 5.5 reads images up to 2576 px on the long edge, and image tokens scale with pixel area (~1 per 28×28 patch). NOVA sends 1920 px by default: enough to read small UI text on a QHD/4K screen at about half the tokens of full resolution. Set `NOVA_VISION_MAX_EDGE` (e.g. 1280 for speed, 2576 for fine print).
- **Rich tool results**: tools can return `ToolOutput` (content blocks plus a UI summary and preview). Images that MCP servers return now reach Claude as images too, instead of being dropped to `[image]`.
- **Privacy**: screenshots are never written to disk. The action log shows a thumbnail of exactly what was captured. The prompt tells NOVA to look only when asked and never to read out passwords or private messages. Text inside the screenshot is treated as content, not instructions (prompt-injection defence). Disable entirely with `NOVA_VISION_ENABLED=false`. In Docker or on a headless server the tool fails gracefully.

## Long-term memory (RAG)

NOVA remembers facts you tell it and answers from documents you upload (PDF, Markdown, text, HTML, CSV).

- **Hybrid retrieval**: dense vectors (`BAAI/bge-small-en-v1.5` on ONNX Runtime via fastembed, no PyTorch) plus **SQLite FTS5 / BM25**, merged with **Reciprocal Rank Fusion**. Vectors catch meaning ("who's on the database?"); BM25 catches exact tokens such as invoice numbers and names.
- **Automatic recall**: every user turn is matched against memory *before* the LLM call, and the best matches are attached to the message. This takes **8–11 ms end to end** (query embedding ~5 ms). A keyword match lets a slightly weaker semantic match through, while unrelated questions ("what's the weather?") recall nothing.
- **Agent tools**: `remember` (de-duplicates near-identical facts), `search_memory` (memories, documents or both) and `forget_memory`.
- **Storage**: a single SQLite file, with the vector matrix rebuilt in memory at startup. No external database to run.
- **UI**: drag-and-drop upload, document and fact lists with delete, and "🧠 memory" / "📄 file.pdf" chips on replies that used recall.

## Wake word ("Hey Nova")

Turn on **Wake word** and NOVA only acts on speech that starts with its name: *"Hey Nova, …"*, *"Nova …"*, *"Okay Nova …"*. A bare *"Hey Nova"* gets an instant *"Yes?"* without an LLM call. After each reply there's an **8-second follow-up window** where you can keep talking without the name, and interrupting NOVA also counts as being in the conversation.

Rather than running a second always-on keyword model, the gate reuses the Whisper pass that already runs for every utterance, so it **adds no latency** and works for **any custom name** without training. Whisper's `hotwords` biasing keeps it reliable:

| Test (5 synthetic voices: US, UK, Indian English) | Result |
|---|---|
| Wake phrase detected ("Hey Nova", "Nova", "Hey Nova, open YouTube", "Okay Nova, …") | **20 / 20** |
| False triggers on similar phrases ("Hey, no problem", "Okay, no way", "Hey, over here", …) | **0 / 18** |
| …on the near-homophone "Hey Noah" | 2 / 2 (expected; rename the assistant if that's a real person in your home) |

## Features

- 🎙 **Hands-free conversation**: no push-to-talk; voice activity detection with a tunable end-of-speech wait
- ✋ **Barge-in**: interrupt at any time; conversation history stays valid
- 🧠 **Claude agent** with parallel tool calls, server-side **web search**, refusal fallbacks and prompt caching
- 🛠 **Typed tool registry**: Pydantic models become strict JSON schemas, and every model-supplied input is validated before it runs
- 💻 **PC control**: open apps and websites, media/volume keys, system status (CPU, RAM, battery)
- 🗣 **Wake word** ("Hey Nova") with a follow-up window and instant acknowledgement
- 📚 **Long-term memory + chat with your documents** (hybrid RAG, automatic recall)
- 🖥 **Desktop app**: Tauri 2 tray app with a global hold-to-talk hotkey that works from any app; launches the backend for you
- 🧭 **Specialist agents + background sub-agents**: a ~4 ms local router picks System / Research / Coding / General per turn without breaking the prompt cache; long jobs run as background agents that report back by voice
- 👁 **Vision**: "what's on my screen?": screenshots of the screen or active window go to Claude as images, and you see a thumbnail of exactly what it saw
- 🔌 **MCP client**: plug in Gmail, Calendar, GitHub, Spotify, filesystem… as Model Context Protocol servers, with a **spoken-confirmation guardrail** for anything that sends, spends, overwrites or deletes
- ⏰ **Timers** that announce themselves out loud
- 📊 **Observability**: per-turn latency breakdown in the UI, Prometheus metrics, structured logs
- 📏 **Eval suite**: 40 scripted voice tasks through the real pipeline (TTS → Whisper → agent), graded on tool calls, end state and an LLM judge; task success, pass^3, WER and per-stage latency
- 🧪 **Tests**: chunker, tool validation and safety, history repair after interruption, and a full WebSocket pipeline test with fakes
- 🐳 **Docker Compose** + **GitHub Actions CI** (lint, format, tests, type-check, build)

## Integrations (MCP)

NOVA is an **MCP client**, so any [Model Context Protocol](https://modelcontextprotocol.io) server becomes a set of voice-controllable tools with no code changes. Copy `backend/mcp_servers.example.json` to `backend/mcp_servers.json` (gitignored) and list your servers in the same format Claude Desktop uses:

```json
{
  "mcpServers": {
    "files":  { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "${USERPROFILE}/Documents"] },
    "github": { "url": "https://api.githubcopilot.com/mcp/", "headers": { "Authorization": "Bearer ${GITHUB_TOKEN}" } },
    "todo":   { "command": "python", "args": ["tests/fixtures/demo_mcp_server.py"], "confirm": "auto" }
  }
}
```

- **Transports**: stdio (local processes; `npx`, `uvx`, `python`) and Streamable HTTP (remote servers with headers). `${VAR}` is expanded from the environment, so tokens live in `.env`, not in the config.
- **Isolation**: each server runs in its own task and connects in the background. A server that crashes or is missing never blocks startup or other servers; its stderr shows in the UI. Tools are namespaced `server__tool`.
- **Spoken-confirmation guardrail**: tools that send, spend, overwrite or destroy something (MCP `destructiveHint`, or names like `send_*`, `create_*`, `delete_*`, `clear_*`, `merge_*`) are **not executed on the first call**; easily undone ones (`add_*`, `set_*`, play/pause/skip) just run. NOVA reads the action back ("I'll email Priya 'running late'. Shall I go ahead?"), and only a clear spoken *yes* on the next turn unlocks **that exact call, once**, with the same tool and identical arguments. This is enforced in code rather than in the prompt, so a prompt injection hidden in an email or web page can't get the model to send something you never approved. Override per server with `"confirm": "always" | "never"`.
- **Validation**: arguments are checked against each tool's JSON Schema before the call. Results are flattened to text and capped at 8 KB to keep turns fast.
- **UI**: the Integrations panel shows status, connect time, tools ("asks first" badges), errors and a reconnect button. The action log shows *awaiting your yes* on guarded calls.

## Quick start (Windows / macOS / Linux)

**Requirements:** Python 3.11+, Node 20+, a Claude API key.

```powershell
# 1. Config
copy .env.example .env          # then set ANTHROPIC_API_KEY (or run `ant auth login`)

# 2. Backend
cd backend
py -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m scripts.download_models      # Kokoro voice (~120 MB); the embedding model downloads on first start
.venv\Scripts\python -m uvicorn app.main:app --port 8000

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev                     # open http://localhost:3000, click the mic and talk
```

Try: *"Open YouTube"* · *"Set a one minute timer for tea"* · *"How's my battery?"* · *"What's the latest news on AI?"* · *"Remember that my exam is on Friday"* · *"Turn the volume down"*. Upload a PDF in the Memory panel, then ask *"what does my resume say about my internship?"*

**Useful scripts** (from `backend/`):

| Command | What it does |
|---|---|
| `python -m scripts.bench_voice` | Benchmarks STT and TTS latency (p50/p90) |
| `python -m scripts.eval_router` | Router accuracy, confusion matrix and latency on held-out utterances (`--tune` = leave-one-out tuning, `--cues` = fallback) |
| `python -m scripts.bench_speculation` | Real-time playback benchmark: speculative vs baseline endpoint latency |
| `python -m scripts.e2e_probe "open youtube"` | Speaks to a running server over WebSocket and prints a timed event log |
| `pytest -q` / `ruff check .` | Tests / lint |
| `npm run desktop` (in `frontend/`) | Desktop app with tray + global hotkey (needs Rust) |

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
    agent/router.py    Local semantic intent router (bge-small + keyword cues)
    agent/specialists.py  Specialist instructions + background agent prompts
    agent/background.py   Background sub-agents + TaskManager
    agent/tools/       Typed tool registry: built-in, memory, vision, delegation tools
    integrations/      mcp_client.py (MCP manager, stdio + HTTP, confirmation guardrail)
    memory/            embeddings.py (bge-small / hashing) · store.py (hybrid RAG) · ingest.py (PDF, chunking)
    vision/            screen.py (mss capture, active window, resize, JPEG, thumbnail)
    voice/             stt.py (faster-whisper) · tts.py (Kokoro / edge) · chunker.py · wake.py
    metrics.py         Turn timers + Prometheus histograms
  evals/               Eval suite: voice_tasks.json · harness (real session, sandboxed tools) · graders · judge · run_eval
  tests/               pytest suite
  scripts/             bench_voice · e2e_probe · download_models
frontend/
  app/page.tsx         Dashboard
  lib/voice-client.ts  WebSocket, mic capture, VAD, gapless playback, barge-in
  lib/vad.ts           Adaptive energy VAD
  lib/desktop.ts       Bridge to the Tauri shell (hotkey / tray events), no-op in a browser
  src-tauri/           Desktop shell (Rust): tray, global push-to-talk, backend launcher
  public/mic-processor.js  AudioWorklet (16 kHz PCM frames + RMS)
  components/          Orb (canvas, audio-reactive) · Transcript · ToolLog · LatencyPanel · MemoryPanel · IntegrationsPanel · TasksPanel
```

## REST API

| Endpoint | Purpose |
|---|---|
| `GET /health` | STT/TTS/LLM/memory status |
| `GET /metrics` | Prometheus metrics |
| `GET /api/tools` | Registered agent tools |
| `GET/POST /api/documents`, `DELETE /api/documents/{name}` | List, upload (multipart) and delete documents |
| `GET /api/memories`, `DELETE /api/memories/{id}` | List and delete saved facts |
| `GET /api/tasks`, `DELETE /api/tasks/{id}` | Background agent tasks: list, cancel |
| `GET /api/route?text=…` | Debug: which specialist would answer |
| `GET /api/integrations`, `POST /api/integrations/{name}/reconnect` | MCP server status and tools; reconnect one |

## WebSocket protocol

| Direction | Message |
|---|---|
| client → server | binary PCM16 frames (16 kHz mono, 20 ms) · `speech_start` · `speech_end` · `text` · `interrupt` · `reset` · `pause` / `resume` (speculation) · `config` (wake word) · `playback_done` |
| server → client | `ready` · `state` · `transcript` · `assistant_delta` · `audio` (seq-ordered clips) · `tool` (start/end) · `turn_end` (latency metrics) · `interrupted` · `notification` · `error` · `partial` (live caption) · `route` (specialist) · `task_update` (background agents) · `recall` · `wake` · `ignored` |

## Roadmap

- [x] Wake word ("Hey Nova") with follow-up window (Phase 2)
- [x] Streaming STT partials + speculative LLM start during the endpoint wait (Phase 4)
- [x] Long-term memory + chat with your documents, hybrid RAG (Phase 2)
- [x] MCP client: plug in Gmail, Calendar, GitHub, Spotify… as MCP servers, with a confirmation guardrail (Phase 3)
- [x] Vision: "what's on my screen?" via screenshots (Phase 5)
- [x] Multi-agent routing + background sub-agents (Phase 6)
- [x] Desktop app (Tauri) with tray and global push-to-talk hotkey (Phase 7)
- [x] Eval suite: task-success rate over scripted voice tasks (Phase 8)
