"""NOVA voice-task eval: task-success rate over scripted voice tasks.

Run from backend/ (the venv's python):

    python -m evals.run_eval --mode oracle          # free: reference answers, real pipeline (~100%)
    python -m evals.run_eval --mode null            # free: NOVA says nothing (~0%)
    python -m evals.run_eval --approve-harness      # once, after reviewing the eval code (live runs only)
    python -m evals.run_eval                        # live: Claude answers, Haiku judges (billed)
    python -m evals.run_eval --judge-selftest       # live: the judge must fail known-bad answers

Options: --reps 3, --text (skip TTS->STT), --cases id1,id2, --tags memory, --variant v1,
--model claude-opus-5-5, --timeout-s 300, --concurrency 1, --no-judge, --no-reply-tts, --fresh.

Output (the build-eval layout): <flow>/<variant>/results.jsonl, traces/<id>_rep<k>.json,
errors.jsonl, summary.json, summary.md. Live runs use .claude/hillclimb/nova-voice;
self-checks use .claude/hillclimb/nova-voice-<mode>. Resumes at the (case, rep) key.
"""

import argparse
import asyncio
import contextvars
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EVALS = Path(__file__).resolve().parent
BACKEND = EVALS.parent
REPO = BACKEND.parent
TASKS = EVALS / "voice_tasks.json"
HARNESS_FILES = ["run_eval.py", "harness.py", "grading.py", "judge.py", "voice_tasks.json"]

# $ per million tokens: (input, output, cache-write multiple, cache-read multiple), from the claude-api skill.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 1.25, 0.05),
    "claude-haiku-5-5": (0.10, 0.50, 1.25, 0.10),
}
METRICS = [
    {"id": "task_success", "label": "Task success", "kind": "binary"},
    {"id": "tools", "label": "Right actions", "kind": "binary"},
    {"id": "reply", "label": "Reply rules", "kind": "binary"},
    {"id": "end_state", "label": "End state", "kind": "binary"},
    {"id": "judge", "label": "Judge", "kind": "binary"},
]
PERF_FIELDS = [
    {"id": "latency_s", "label": "Case time", "unit": "s"},
    {"id": "first_audio_ms", "label": "First audio", "unit": "ms"},
    {"id": "stt_ms", "label": "STT", "unit": "ms"},
    {"id": "wer", "label": "WER"},
    {"id": "tool_calls", "label": "Tool calls"},
    {"id": "web_searches", "label": "Web searches"},
]

_retries: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar("retries", default=None)


# ---------------------------------------------------------------- setup
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["live", "oracle", "null", "constant"], default="live")
    p.add_argument("--variant", default="baseline")
    p.add_argument("--model", default=None, help="model under test (default: NOVA's configured model)")
    p.add_argument("--judge-model", default="claude-haiku-5-5")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--text", action="store_true", help="type the requests instead of speaking them")
    p.add_argument("--no-reply-tts", action="store_true", help="don't synthesize NOVA's replies (faster)")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--cases", default="", help="comma-separated case ids")
    p.add_argument("--tags", default="", help="comma-separated tags; a case runs if it has any of them")
    p.add_argument("--timeout-s", type=float, default=300, help="hard wall-clock ceiling per case")
    p.add_argument("--concurrency", type=int, default=1, help="cases in flight (1 keeps latency clean)")
    p.add_argument(
        "--out", default=None, help="flow directory (default: .claude/hillclimb/nova-voice[-mode])"
    )
    p.add_argument("--fresh", action="store_true", help="delete this variant's earlier results first")
    p.add_argument("--approve-harness", action="store_true", help="record the reviewed eval code as approved")
    p.add_argument("--judge-selftest", action="store_true")
    p.add_argument("--hash-embedder", action="store_true", help=argparse.SUPPRESS)  # tests: no model download
    return p.parse_args(argv)


def load_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    cases = json.loads(TASKS.read_text("utf-8"))["cases"]
    ids = {c["id"] for c in cases}
    if len(ids) != len(cases):
        raise SystemExit("duplicate case ids in voice_tasks.json")
    if args.cases:
        want = set(args.cases.split(","))
        if unknown := want - ids:
            raise SystemExit(f"unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in want]
    if args.tags:
        tags = set(args.tags.split(","))
        cases = [c for c in cases if tags & set(c["tags"])]
    return cases


def harness_sha() -> str:
    h = hashlib.sha256()
    for name in sorted(HARNESS_FILES):
        h.update(name.encode() + b"\0" + hashlib.sha256((EVALS / name).read_bytes()).digest())
    return h.hexdigest()


def gate(flow: Path, approve: bool) -> bool:
    """Live runs execute only eval code the user has approved (a sha over the runner, graders and tasks)."""
    marker = flow / "harness.sha256"
    sha = harness_sha()
    if approve:
        flow.mkdir(parents=True, exist_ok=True)
        marker.write_text(sha + "\n", "utf-8")
        print(f"approved eval harness {sha[:12]}")
        return True
    if marker.exists() and marker.read_text("utf-8").strip() == sha:
        return True
    state = "changed since it was approved" if marker.exists() else "not approved yet"
    print(f"The eval code is {state}. Review evals/ and run once with --approve-harness.", file=sys.stderr)
    return False


class SilentTTS:
    name = "silent"

    async def synthesize(self, text: str) -> bytes:
        return b"\0\0"


class NoSTT:
    ready = False

    async def transcribe(self, pcm16: bytes) -> str:
        raise RuntimeError("STT is off in --text mode")


async def build_env(args: argparse.Namespace):
    from app.power import disable_background_throttling

    disable_background_throttling()  # same speed the live server gets
    from app.agent.router import Router
    from app.config import Settings
    from app.memory.embeddings import FastEmbedder, HashEmbedder
    from app.voice.stt import WhisperSTT
    from app.voice.tts import KokoroTTS, create_tts
    from evals.harness import Env, UserVoice

    base = Settings()
    voice = not args.text
    kokoro = None
    if voice or not args.no_reply_tts:
        kokoro = await asyncio.to_thread(create_tts, base)
        if voice and not isinstance(kokoro, KokoroTTS):
            raise SystemExit("Voice mode needs the local Kokoro models in backend/models (or use --text).")
    stt: Any = NoSTT()
    if voice:
        stt = WhisperSTT(base)
        await asyncio.to_thread(stt.load)
    embedder = (
        HashEmbedder() if args.hash_embedder else await asyncio.to_thread(FastEmbedder, base.embedding_model)
    )
    live = None
    if args.mode == "live" or args.judge_selftest:
        import anthropic

        def count(response):  # SDK retries (with jittered backoff) show up as 429/5xx responses
            if response.status_code in (429, 500, 502, 503, 504, 529) and (box := _retries.get()) is not None:
                box[0] += 1

        live = anthropic.AsyncAnthropic(
            max_retries=4,
            http_client=anthropic.DefaultAsyncHttpxClient(event_hooks={"response": [_async(count)]}),
        )
    return Env(
        mode=args.mode,
        model=args.model or base.llm_model,
        voice=voice,
        stt=stt,
        tts=SilentTTS() if args.no_reply_tts else kokoro,
        user_voice=UserVoice(kokoro) if voice else None,
        embedder=embedder,
        router=Router(embedder) if base.routing else None,
        live_client=live,
    )


def _async(fn):
    async def hook(response):
        fn(response)

    return hook


# ---------------------------------------------------------------- one (case, rep)
def classify(e: BaseException | None) -> str:
    import anthropic

    if isinstance(e, anthropic.RateLimitError):
        return "rate_limited"
    if isinstance(e, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return "auth_error"
    if isinstance(e, anthropic.APIStatusError | anthropic.APIConnectionError):
        return "serving_error"
    return "app_error" if e is not None else "harness_error"


def trace_of(case: dict[str, Any], out: dict[str, Any]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = [{"role": "system", "content": out["system"]}]
    for t in out["turns"]:
        user = (
            t["heard"]
            if t["heard"] == t["said"] or not t["heard"]
            else f"{t['heard']}\n\n(said: {t['said']})"
        )
        turns.append({"role": "user", "content": user or t["said"]})
        for c in t["calls"]:
            turns.append(
                {
                    "role": "tool_call",
                    "name": c["name"],
                    "content": json.dumps(c["args"], indent=2, default=str),
                }
            )
            res = ("ERROR: " if c["is_error"] else "") + str(c["result"])
            turns.append({"role": "tool_result", "name": c["name"], "content": res})
        turns.append({"role": "assistant", "content": t["reply"]})
    return turns


class Run:
    def __init__(self, args: argparse.Namespace, env: Any, vdir: Path):
        self.args, self.env, self.vdir = args, env, vdir
        self.results = vdir / "results.jsonl"
        self.errors = vdir / "errors.jsonl"
        self.n_done = 0

    def write_error(
        self, case: dict[str, Any], rep: int, cls: str, msg: str, rec: Any, retries: int, **extra
    ) -> None:
        row = {
            "prompt_id": case["id"],
            "rep": rep,
            "failure_class": cls,
            "error": msg[:2000],
            "retries": retries,
            "model": ",".join(rec.models()) or None,
            "usage": rec.usage(),
            **extra,
        }
        with self.errors.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  ! {case['id']} rep{rep}: {cls}: {msg[:160]}")

    async def one(self, case: dict[str, Any], rep: int) -> None:
        from evals.grading import TurnRecord, check_end_state, check_turn, grade, wer
        from evals.harness import HarnessError, Recorder, TurnError, run_case
        from evals.judge import judge, render_transcript

        rec = Recorder()
        box = [0]
        _retries.set(box)
        try:
            out = await asyncio.wait_for(run_case(self.env, case, rec), self.args.timeout_s)
        except TimeoutError:
            return self.write_error(
                case, rep, "timeout", f"exceeded {self.args.timeout_s:.0f} s", rec, box[0]
            )
        except HarnessError as e:
            return self.write_error(case, rep, "harness_error", str(e), rec, box[0])
        except TurnError as e:
            cls = classify(e.cause)
            return self.write_error(case, rep, cls, f"{e} ({type(e.cause).__name__}: {e.cause})", rec, box[0])
        except Exception as e:
            return self.write_error(
                case, rep, "harness_error", "".join(traceback.format_exception(e))[-1500:], rec, box[0]
            )
        if rec.mismatch:
            return self.write_error(
                case,
                rep,
                "served_model_mismatch",
                f"asked for {self.env.model}, got {rec.mismatch}",
                rec,
                box[0],
            )

        multi = len(case["turns"]) > 1
        checks = []
        for i, (turn, t) in enumerate(zip(case["turns"], out["turns"], strict=True)):
            tr = TurnRecord(t["said"], t["heard"], t["reply"], t["calls"])
            checks += check_turn(
                turn, tr, {"memories": out["seeded_memories"]}, f"t{i + 1}." if multi else ""
            )
        checks += check_end_state(case.get("end_state", {}), out["state"])

        verdict = None
        if self.env.mode == "live" and not self.args.no_judge:
            try:
                verdict = await judge(
                    self.env.live_client,
                    case["judge"],
                    render_transcript(out["turns"], out["local_time"]),
                    self.args.judge_model,
                )
            except Exception as e:
                return self.write_error(case, rep, "grader_error", f"judge failed: {e}", rec, box[0])
        g = grade(checks, verdict.passed if verdict else None)

        stops = rec.stop_reasons()
        turn_meta, edits, words, stt, first_audio = [], 0, 0, [], []
        for t in out["turns"]:
            e_w = wer(t["said"], t["heard"]) if self.env.voice else (0, 0)
            edits, words = edits + e_w[0], words + e_w[1]
            m = t["metrics"]
            if "stt" in m:
                stt.append(m["stt"])
            if "first_audio" in m:
                first_audio.append(m["first_audio"])
            turn_meta.append(
                {
                    "said": t["said"],
                    "heard": t["heard"],
                    "route": t["route"],
                    "metrics": m,
                    "wer_edits": e_w[0],
                    "wer_words": e_w[1],
                }
            )
        failed = [c for c in checks if not c.passed]
        explanation = {
            grp: "; ".join(f"{c.name}: {c.detail}" for c in failed if c.group == grp) or "ok"
            for grp in ("tools", "reply", "end_state")
        }
        if verdict:
            explanation["judge"] = verdict.reason
        explanation["task_success"] = (
            "pass" if g["task_success"] else "fail: " + (", ".join(c.name for c in failed) or "judge")
        )
        calls = [c for t in out["turns"] for c in t["calls"]]
        row = {
            "prompt_id": case["id"],
            "rep": rep,
            "prompt": "\n".join(t["say"] for t in case["turns"]),
            "tags": case["tags"],
            "status": "truncated" if "max_tokens" in stops else "ok",
            "stop_reason": stops[-1] if stops else None,
            "grade": g,
            "explanation": explanation,
            "model": ",".join(rec.models()),
            "usage": rec.usage(),
            "judge_model": verdict.model if verdict else None,
            "judge_usage": verdict.usage if verdict else None,
            "latency_s": round(out["latency_s"], 2),
            "first_audio_ms": round(float(np.mean(first_audio)), 1) if first_audio else None,
            "stt_ms": round(float(np.mean(stt)), 1) if stt else None,
            "wer": round(edits / words, 4) if words else None,
            "tool_calls": len(calls),
            "web_searches": sum(c["name"] == "web_search" for c in calls),
            "meta": {
                "mode": self.env.mode,
                "voice": self.env.voice,
                "retries": box[0],
                "refusal": "refusal" in stops,
                "turns": turn_meta,
                "failed_checks": [c.__dict__ for c in failed],
                "effects": out["effects"],
            },
        }
        traces = self.vdir / "traces"
        (traces / f"{case['id']}_rep{rep}.json").write_text(
            json.dumps(trace_of(case, out), indent=1), "utf-8"
        )
        with self.results.open("a", encoding="utf-8") as f:  # written as each case completes
            f.write(json.dumps(row, default=str) + "\n")
        self.n_done += 1
        mark = "PASS" if g["task_success"] else "fail"
        print(
            f"  {mark} {case['id']} rep{rep} ({out['latency_s']:.1f}s)"
            + ("" if g["task_success"] else f"  [{explanation['task_success']}]")
        )


def done_keys(results: Path) -> set[tuple[str, int]]:
    if not results.exists():
        return set()
    return {(r["prompt_id"], r["rep"]) for r in map(json.loads, results.read_text("utf-8").splitlines()) if r}


# ---------------------------------------------------------------- summary
def _cost(model: str | None, usage: dict[str, int] | None) -> float | None:
    if not usage or not any(usage.values()):
        return 0.0
    if not model or model.split(",")[0] not in PRICES:
        return None
    pin, pout, cw, cr = PRICES[model.split(",")[0]]
    return (
        usage.get("input_tokens", 0) * pin
        + usage.get("output_tokens", 0) * pout
        + usage.get("cache_creation_input_tokens", 0) * pin * cw
        + usage.get("cache_read_input_tokens", 0) * pin * cr
    ) / 1e6


def _pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 1) if xs else None


def summarize(vdir: Path, reps: int) -> dict[str, Any]:
    rows = {}
    if (vdir / "results.jsonl").exists():
        for line in (vdir / "results.jsonl").read_text("utf-8").splitlines():
            if line:
                r = json.loads(line)
                rows[(r["prompt_id"], r["rep"])] = r
    errors = (
        [json.loads(x) for x in (vdir / "errors.jsonl").read_text("utf-8").splitlines() if x]
        if (vdir / "errors.jsonl").exists()
        else []
    )
    open_errors = [e for e in errors if (e["prompt_id"], e["rep"]) not in rows]  # a later success supersedes
    ok = [r for r in rows.values() if r["status"] == "ok"]
    by_case: dict[str, list[dict]] = defaultdict(list)
    for r in ok:
        by_case[r["prompt_id"]].append(r)

    def metric(mid: str) -> dict[str, Any]:
        means = [
            np.mean([r["grade"][mid] for r in rs])
            for rs in by_case.values()
            if all(mid in r["grade"] for r in rs)
        ]
        if not means:
            return {"mean": None, "n": 0}
        m = float(np.mean(means))
        half = 1.96 * float(np.std(means, ddof=1)) / math.sqrt(len(means)) if len(means) > 1 else None
        return {"mean": round(m, 4), "ci95": round(half, 4) if half is not None else None, "n": len(means)}

    full = [rs for rs in by_case.values() if len(rs) >= reps]
    pass_k = (
        round(float(np.mean([all(r["grade"]["task_success"] for r in rs[:reps]) for rs in full])), 4)
        if full
        else None
    )
    cats: dict[str, list[float]] = defaultdict(list)
    for rs in by_case.values():
        cats[rs[0]["tags"][0]].append(float(np.mean([r["grade"]["task_success"] for r in rs])))
    turns = [t for r in ok for t in r["meta"]["turns"]]
    m = lambda k: [t["metrics"][k] for t in turns if k in t["metrics"]]  # noqa: E731
    ttft = [
        t["metrics"]["llm_first_token"] - t["metrics"].get("recall", 0)
        for t in turns
        if "llm_first_token" in t["metrics"]
    ]
    edits, words = sum(t["wer_edits"] for t in turns), sum(t["wer_words"] for t in turns)
    model_cost = [_cost(r["model"], r["usage"]) for r in rows.values()] + [
        _cost(e.get("model"), e.get("usage")) for e in errors
    ]
    judge_cost = [
        _cost(r.get("judge_model"), r.get("judge_usage")) for r in rows.values() if r.get("judge_usage")
    ]
    tok = defaultdict(int)
    for r in [*rows.values(), *errors]:
        for k, v in (r.get("usage") or {}).items():
            tok[k] += v
    by_class: dict[str, int] = defaultdict(int)
    for e in open_errors:
        by_class[e["failure_class"]] += 1
    s = {
        "variant": vdir.name,
        "cases": len(by_case),
        "reps": reps,
        "rows_ok": len(ok),
        "rows_truncated": sum(r["status"] == "truncated" for r in rows.values()),
        "errors": {"total": len(open_errors), "by_class": dict(by_class)},
        "models": sorted({r["model"] for r in rows.values() if r["model"]}),
        "metrics": {x["id"]: metric(x["id"]) for x in METRICS},
        f"pass^{reps}": pass_k,
        "by_category": {k: round(float(np.mean(v)), 4) for k, v in sorted(cats.items())},
        "wer": round(edits / words, 4) if words else None,
        "latency_ms": {
            "stt": {"p50": _pct(m("stt"), 50), "p90": _pct(m("stt"), 90)},
            "route": {"p50": _pct(m("route_ms"), 50), "p90": _pct(m("route_ms"), 90)},
            "llm_ttft": {"p50": _pct(ttft, 50), "p90": _pct(ttft, 90)},
            "first_audio": {"p50": _pct(m("first_audio"), 50), "p90": _pct(m("first_audio"), 90)},
            "turn_total": {"p50": _pct(m("llm_done"), 50), "p90": _pct(m("llm_done"), 90)},
        },
        "tokens": dict(tok),
        "cost_usd": {
            "model": None if None in model_cost else round(sum(model_cost), 4),
            "judge": None if None in judge_cost else round(sum(judge_cost), 4),
        },
        "retries": sum(r["meta"].get("retries", 0) for r in rows.values())
        + sum(e.get("retries", 0) for e in errors),
        "failing_cases": sorted(
            k for k, rs in by_case.items() if not all(r["grade"]["task_success"] for r in rs)
        ),
    }
    (vdir / "summary.json").write_text(json.dumps(s, indent=2), "utf-8")
    (vdir / "summary.md").write_text(summary_md(s), "utf-8")
    return s


def summary_md(s: dict[str, Any]) -> str:
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    scripted = bool(s["models"]) and all(m.startswith("scripted-") for m in s["models"])

    def money(x):
        if scripted:
            return "none (scripted Claude, no API calls)"
        return "not measured" if x is None else f"${x:.4f}"

    ts = s["metrics"]["task_success"]
    ci = f" ± {100 * ts['ci95']:.1f} pts" if ts.get("ci95") is not None else ""
    pass_k = s[f"pass^{s['reps']}"]
    lines = [
        f"# NOVA voice eval: {s['variant']}",
        "",
        f"**Task success {pct(ts['mean'])}{ci}** (95% CI over {s['cases']} cases), "
        f"**pass^{s['reps']} {pct(pass_k)}** (all {s['reps']} reps passed).",
        f"Model: {', '.join(s['models']) or 'n/a'}. Rows scored: {s['rows_ok']}, "
        f"truncated: {s['rows_truncated']}, "
        f"not scored (errors): {s['errors']['total']} {s['errors']['by_class'] or ''}.",
        "",
        "| metric | score |",
        "|---|---|",
        *(f"| {m['label']} | {pct(s['metrics'][m['id']]['mean'])} |" for m in METRICS),
        f"| Speech recognition WER | {pct(s['wer'])} |",
        "",
        "| category | task success |",
        "|---|---|",
        *(f"| {k} | {pct(v)} |" for k, v in s["by_category"].items()),
        "",
        "| latency (ms) | p50 | p90 |",
        "|---|---|---|",
        *(f"| {k} | {v['p50']} | {v['p90']} |" for k, v in s["latency_ms"].items()),
        "",
        f"Cost: model {money(s['cost_usd']['model'])}, judge {money(s['cost_usd']['judge'])}. "
        f"Tokens: {s['tokens'] or 'none'}. Retries: {s['retries']}.",
        "",
        f"Failing cases: {', '.join(s['failing_cases']) or 'none'}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- entry points
async def judge_selftest(args: argparse.Namespace) -> int:
    from evals.judge import SELFTEST, judge, render_transcript

    env = await build_env(argparse.Namespace(**{**vars(args), "text": True, "no_reply_tts": True}))
    status = {
        "name": "system_status",
        "args": {},
        "is_error": False,
        "result": '{"battery_percent": 76, "plugged_in": false}',
    }
    cases = [(c, r, why, True) for c, r, why in SELFTEST] + [
        (
            "Reports the battery at 76% from the tool result.",
            "You're at seventy-six percent, not plugged in.",
            "correct answer",
            False,
        )
    ]
    bad = 0
    for criterion, reply, why, must_fail in cases:
        milk = "milk" in criterion
        said = "Add milk to my list." if milk else "How's my battery?"
        calls = [] if milk else [status]
        t = render_transcript(
            [{"said": said, "heard": said, "reply": reply, "calls": calls}], "Monday 1 June 2026, 09:00 AM"
        )
        v = await judge(env.live_client, criterion, t, args.judge_model)
        ok = v.passed != must_fail
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} [{why}] judge said {'pass' if v.passed else 'fail'}: {v.reason}")
    print("judge self-test", "passed" if not bad else f"FAILED ({bad})")
    return 1 if bad else 0


async def amain(args: argparse.Namespace) -> int:
    os.chdir(BACKEND)  # model paths in Settings are relative to backend/
    from dotenv import load_dotenv

    load_dotenv(BACKEND / ".env")
    load_dotenv(REPO / ".env")
    if os.environ.get("ANTHROPIC_API_KEY") == "":
        del os.environ["ANTHROPIC_API_KEY"]  # an empty key must not shadow an `ant auth login` profile
    if args.judge_selftest:
        return await judge_selftest(args)

    cases = load_cases(args)
    flow = (
        Path(args.out)
        if args.out
        else REPO
        / ".claude"
        / "hillclimb"
        / ("nova-voice" if args.mode == "live" else f"nova-voice-{args.mode}")
    )
    if args.mode == "live" and not gate(flow, args.approve_harness):
        return 2
    if args.approve_harness:
        return 0
    vdir = flow / args.variant
    if args.fresh and vdir.exists():
        shutil.rmtree(vdir)
    (vdir / "traces").mkdir(parents=True, exist_ok=True)
    state = flow / "_state.json"
    if not state.exists():
        state.write_text(
            json.dumps(
                {
                    "flow": flow.name,
                    "metrics": METRICS,
                    "perf_fields": PERF_FIELDS,
                    "harness_paths": [f"backend/evals/{f}" for f in HARNESS_FILES],
                    "prices": {k: {"in": v[0], "out": v[1]} for k, v in PRICES.items()},
                },
                indent=2,
            ),
            "utf-8",
        )

    t0 = time.perf_counter()
    print(f"loading models ({'voice' if not args.text else 'text'} mode)...")
    env = await build_env(args)
    run = Run(args, env, vdir)
    skip = done_keys(run.results)
    work = [(c, r) for c in cases for r in range(args.reps) if (c["id"], r) not in skip]
    print(
        f"{len(cases)} cases x {args.reps} reps, mode={args.mode}, model={env.model}: "
        f"{len(work)} to run, {len(skip)} already done"
    )
    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(c, r):
        async with sem:
            await run.one(c, r)

    await asyncio.gather(*(guarded(c, r) for c, r in work))
    s = summarize(vdir, args.reps)
    ts = s["metrics"]["task_success"]
    ci = f" ± {100 * ts['ci95']:.1f}" if ts.get("ci95") is not None else ""
    mean = "n/a" if ts["mean"] is None else f"{100 * ts['mean']:.1f}%"
    pk = s[f"pass^{args.reps}"]
    print(
        f"\ntask success {mean}{ci} over {s['cases']} cases; pass^{args.reps} "
        f"{'n/a' if pk is None else f'{100 * pk:.1f}%'}; WER {s['wer']}; errors {s['errors']}; "
        f"{time.perf_counter() - t0:.0f} s"
    )
    print(f"summary: {vdir / 'summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(amain(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
