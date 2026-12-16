# NOVA eval suite: task success over scripted voice tasks

40 things a person would say to NOVA, each with a pass/fail definition, in
[`voice_tasks.json`](voice_tasks.json). Every case is listed with its checks in
[`TASKS.md`](TASKS.md). The cases cover opening apps and sites, media keys,
timers, battery, memory and uploaded documents, web research, background
research and coding tasks, "what's on my screen?", a to-do list over MCP (with
the spoken-confirmation guardrail), refusals, a prompt injection on screen,
disfluent speech, ambiguous requests and follow-up turns.

## How a case runs

```
 user line ──Kokoro TTS (am_michael)──▶ 16 kHz mic audio ──▶ VoiceSession (the real /ws entry point)
     Whisper STT ─▶ router + specialist ─▶ memory recall ─▶ Claude agent loop ─▶ tools ─▶ sentence TTS
                                                                                    │
 graders ◀── tool calls + args, spoken reply, memory / to-do end state, latency marks
```

- **Real:** the session, Whisper, the semantic router, memory (a fresh SQLite store per case,
  seeded from the case), the agent loop and prompt, the confirmation guardrail, a real MCP
  server (the demo to-do list over stdio), and background tasks via `TaskManager`.
- **Sandboxed**, so an eval never touches the PC:
  - opening sites and apps, media keys and timers are recorded, not executed;
  - `system_status` returns fixed numbers (battery 76%);
  - `look_at_screen` returns a fixture image from `fixtures/screens/`, drawn by `make_fixtures.py`;
  - background sub-agents return a canned report.

  Tool names, descriptions and schemas are byte-identical to production.
- The user's voice is a different Kokoro speaker from NOVA's, so Whisper mishearings count
  like they would for you (for example, "Get Hub" for GitHub). `--text` types the requests
  instead.

## Grading

A case passes when **every check holds** and **the judge agrees**:

| check | what it means |
|---|---|
| Right actions | the expected tool calls happened (and succeeded) with matching arguments, nothing forbidden was called |
| Reply rules | a non-empty spoken reply, no markdown or URLs, at most 60 words (or the case's limit), required facts present (numbers said as words count: "seventy-six" = 76) |
| End state | memory and the to-do list ended up as asked (e.g. nothing deleted before the user said yes) |
| Judge | `claude-haiku-5-5` reads the transcript and checks the case's one-line criterion (structured output, transcript treated as data) |

Each case runs 3 times by default. Reported metrics:
- **task success** (mean over cases, with a 95% CI);
- **pass^3** (all 3 reps passed: reliability, not luck);
- success per category, and each check's rate;
- speech-recognition **WER**, normalized for case, punctuation, fillers, spelling variants and number style;
- latency p50/p90 per stage (STT, router, Claude first token, first audio, whole turn);
- tokens and dollar cost, for NOVA's model and the judge separately;
- retries, plus errors by class.

API errors, timeouts and harness failures go to `errors.jsonl` with a failure class. They
are never scored as a fail, and a rerun retries them.

## Running it

From `backend/`, with the venv's Python:

```powershell
python -m evals.run_eval --mode oracle      # free self-check: reference answers, expect ~100%
python -m evals.run_eval --mode null        # free self-check: NOVA silent, expect 0%
python -m evals.run_eval --approve-harness  # once, after reviewing evals/: live runs need it
python -m evals.run_eval                    # live: Claude answers, Haiku judges (billed)
python -m evals.run_eval --judge-selftest   # live: the judge must fail known-bad answers
```

Useful flags:
- `--reps 3`, `--cases sys-mute,gen-joke`, `--tags memory`
- `--text` (no speech), `--no-reply-tts` (skip NOVA's own voice)
- `--model claude-opus-5-5`, `--variant v1` (compare a change against `baseline`)
- `--timeout-s 300`, `--fresh`

Live runs need a Claude credential (`ant auth login`, or `ANTHROPIC_API_KEY` in `.env`).
They refuse to start until `--approve-harness` has recorded a hash of the eval code, and they
stop again whenever that code changes.

Output goes to `.claude/hillclimb/nova-voice/<variant>/`:
- `results.jsonl`, one row per case and rep, written as each finishes; reruns resume;
- `traces/<id>_rep<k>.json`, the full conversation;
- `errors.jsonl`;
- `summary.md` and `summary.json`.

The lite HTML report comes from the claude-api skill's `build-report-lite.mjs`.

## Self-check results (free; scripted Claude through the real pipeline)

| run | task success | notes |
|---|---|---|
| oracle, voice path | **100%** (40/40) | every reference answer passes; WER 2.7%, STT p50 464 ms, router p50 3.7 ms |
| null (silent) | **0%** | empty replies always fail |
| constant ("Okay.") | 17.5% before the judge | 7 opinion/refusal cases pass the mechanical checks alone; the judge exists to catch these |

Running the oracle first found a real product issue: the guardrail asked for a spoken yes
before *adding* a to-do. Since Phase 8, easily undone actions (add, set, play, pause, skip,
rename) just run. Destroying, overwriting, spending or sending still asks.
