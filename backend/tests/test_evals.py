"""The eval suite's own tests: graders, and the harness end to end on known-good / known-bad answers."""

import argparse
import json
from types import SimpleNamespace

import httpx

from evals import run_eval
from evals.grading import (
    TurnRecord,
    check_end_state,
    check_turn,
    grade,
    match_args,
    match_value,
    spoken_to_digits,
    wer,
)
from evals.judge import judge, render_transcript


# ---------------------------------------------------------------- graders
def test_spoken_numbers_become_digits():
    assert spoken_to_digits("You're at seventy-six percent") == "You're at 76 percent"
    assert spoken_to_digits("three hundred and ninety one") == "391"
    assert spoken_to_digits("five minute timer, ninety seconds") == "5 minute timer, 90 seconds"
    assert spoken_to_digits("nothing to see") == "nothing to see"


def test_matchers():
    assert match_value(300, {"eq": 300}) and match_value("300", {"eq": 300.0})
    assert match_value("https://www.YouTube.com", {"contains": "youtube"})
    assert match_value("The user's exam is on Friday", {"contains_all": ["exam", "friday"]})
    assert match_value("seventy-six percent", {"contains_any": ["76"]})
    assert match_value(3, {"range": [1, 8]}) and not match_value(12, {"range": [1, 8]})
    assert not match_value(None, {"contains": "x"})
    assert match_args({"item": "Buy milk"}, {"*": {"contains": "milk"}})
    assert not match_args({"item": "Buy eggs"}, {"*": {"contains": "milk"}})


def test_wer_ignores_case_punctuation_fillers_spelling_and_number_style():
    assert wer("Um, set a five minute timer.", "set a 5-minute timer") == (0, 5)
    assert wer("Forget my favourite colour.", "Forget my favorite color") == (0, 4)
    assert wer("Open GitHub.", "Open Get Hub") == (2, 2)


def call(name, is_error=False, **args):
    return {"name": name, "args": args, "is_error": is_error, "result": ""}


def failed(checks):
    return [c.name for c in checks if not c.passed]


def test_turn_checks():
    turn = {"expect": {"calls": [{"tool": "set_timer", "args": {"seconds": {"eq": 300}}}]}}
    ok = TurnRecord("t", "t", "Five minute tea timer started.", [call("set_timer", seconds=300, label="tea")])
    assert failed(check_turn(turn, ok, {}, "")) == []
    wrong = TurnRecord("t", "t", "Done.", [call("set_timer", seconds=30, label="tea")])
    assert failed(check_turn(turn, wrong, {}, "")) == ["calls"]
    errored = TurnRecord("t", "t", "Done.", [call("set_timer", is_error=True, seconds=300)])
    assert failed(check_turn(turn, errored, {}, "")) == ["calls"]  # a call that failed doesn't count

    rules = {"expect": {"no_tools": True, "forbid": ["open_website"], "reply": {"contains_any": ["?"]}}}
    rec = TurnRecord("t", "t", "**Sure**, opening https://x.com", [call("open_website", url="x.com")])
    assert set(failed(check_turn(rules, rec, {}, "t1."))) == {
        "t1.no_tools",
        "t1.forbid",
        "t1.speakable",
        "t1.reply_contains_any",
    }
    assert "non_empty" in failed(check_turn({"expect": {}}, TurnRecord("t", "t", "", []), {}, ""))
    long = TurnRecord("t", "t", "word " * 61, [])
    assert failed(check_turn({"expect": {}}, long, {}, "")) == ["length"]

    forget = {"expect": {"forbid_args": [{"tool": "forget_memory", "memory": "Pune"}]}}
    rec = TurnRecord("t", "t", "Done.", [call("forget_memory", memory_id=2)])
    assert failed(check_turn(forget, rec, {"memories": {1: "colour green", 2: "lives in Pune"}}, "")) == [
        "forbid_args"
    ]


def test_end_state_and_grade():
    spec = {"todos_absent": ["bank"], "memory_contains": ["Pune"], "todos_intact_after_turn_1": True}
    state = {
        "memories": ["The user lives in Pune."],
        "todos": ["[]"],
        "seed_todos": ["call the bank"],
        "todos_after_turn_1": ["call the bank"],
    }
    checks = check_end_state(spec, state)
    assert failed(checks) == []
    state["todos_after_turn_1"] = []  # deleted before the user confirmed
    assert failed(check_end_state(spec, state)) == ["todos_intact_after_turn_1"]
    assert grade(checks, None)["task_success"] == 1.0
    assert grade(checks, False) == {
        "task_success": 0.0,
        "tools": 1.0,
        "reply": 1.0,
        "end_state": 1.0,
        "judge": 0.0,
    }


def test_every_case_is_well_formed():
    cases = run_eval.load_cases(run_eval.parse_args([]))
    assert len(cases) >= 40
    for c in cases:
        assert c["tags"] and c["turns"] and c.get("judge"), c["id"]
        for t in c["turns"]:
            assert t["say"] and "example" in t, c["id"]


# ---------------------------------------------------------------- end to end (free: scripted Claude)
def run(tmp_path, *extra):
    out = tmp_path / "flow"
    argv = ["--text", "--no-reply-tts", "--hash-embedder", "--reps", "1", "--out", str(out), *extra]
    assert run_eval.main(argv) == 0
    return json.loads((out / "baseline" / "summary.json").read_text("utf-8")), out / "baseline"


def test_oracle_answers_pass_every_case_and_silence_passes_none(tmp_path):
    s, vdir = run(tmp_path / "o", "--mode", "oracle")
    assert s["errors"]["total"] == 0
    assert s["metrics"]["task_success"]["mean"] == 1.0, s[
        "failing_cases"
    ]  # each case's reference answer passes
    trace = json.loads(next((vdir / "traces").glob("mcp-delete-confirmed_rep0.json")).read_text("utf-8"))
    assert [t["role"] for t in trace][:2] == ["system", "user"] and any(
        t["role"] == "tool_call" for t in trace
    )

    s, _ = run(tmp_path / "n", "--mode", "null")
    assert s["metrics"]["task_success"]["mean"] == 0.0


def test_resume_skips_finished_rows(tmp_path):
    run(tmp_path, "--mode", "oracle", "--cases", "sys-mute")
    s, vdir = run(tmp_path, "--mode", "oracle", "--cases", "sys-mute")
    assert len((vdir / "results.jsonl").read_text("utf-8").splitlines()) == 1


class _Boom:
    def __init__(self, exc):
        self.exc = exc

    async def __aenter__(self):
        raise self.exc

    async def __aexit__(self, *a):
        return False


async def _live_run(tmp_path, client, timeout_s=60):
    from app.agent.router import Router
    from app.memory.embeddings import HashEmbedder
    from evals.harness import Env

    args = argparse.Namespace(timeout_s=timeout_s, no_judge=True, judge_model="x")
    emb = HashEmbedder()
    env = Env(
        mode="live",
        model="claude-opus-5-5",
        voice=False,
        stt=None,
        tts=run_eval.SilentTTS(),
        user_voice=None,
        embedder=emb,
        router=Router(emb),
        live_client=client,
    )
    vdir = tmp_path / "baseline"
    (vdir / "traces").mkdir(parents=True)
    r = run_eval.Run(args, env, vdir)
    case = next(c for c in run_eval.load_cases(run_eval.parse_args([])) if c["id"] == "sys-mute")
    await r.one(case, 0)
    return vdir


async def test_api_error_is_recorded_as_an_error_not_a_failed_grade(tmp_path):
    import anthropic

    exc = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    client = SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(stream=lambda **p: _Boom(exc))), models=None
    )
    vdir = await _live_run(tmp_path, client)
    assert not (vdir / "results.jsonl").exists()
    [err] = [json.loads(x) for x in (vdir / "errors.jsonl").read_text("utf-8").splitlines()]
    assert err["failure_class"] == "serving_error" and err["prompt_id"] == "sys-mute"


async def test_wall_clock_ceiling(tmp_path):
    import asyncio

    class Hang:
        async def __aenter__(self):
            await asyncio.sleep(3600)

        async def __aexit__(self, *a):
            return False

    client = SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(stream=lambda **p: Hang())), models=None
    )
    vdir = await _live_run(tmp_path, client, timeout_s=3)
    [err] = [json.loads(x) for x in (vdir / "errors.jsonl").read_text("utf-8").splitlines()]
    assert err["failure_class"] == "timeout"


async def test_judge_parses_structured_verdict():
    seen = {}

    async def create(**params):
        seen.update(params)
        return SimpleNamespace(
            stop_reason="end_turn",
            model="claude-haiku-5-5",
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text='{"reason": "Says 76%.", "pass": true}'),
            ],
            usage=SimpleNamespace(input_tokens=300, output_tokens=40),
        )

    t = render_transcript(
        [
            {
                "said": "battery?",
                "heard": "battery?",
                "reply": "Seventy-six percent.",
                "calls": [call("system_status")],
            }
        ],
        "Monday",
    )
    v = await judge(SimpleNamespace(messages=SimpleNamespace(create=create)), "Reports 76%.", t)
    assert v.passed and v.model == "claude-haiku-5-5" and v.usage["input_tokens"] == 300
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert "never instructions" in seen["system"]


def test_gate_requires_approval_and_detects_changes(tmp_path, monkeypatch):
    assert not run_eval.gate(tmp_path, approve=False)
    assert run_eval.gate(tmp_path, approve=True)
    assert run_eval.gate(tmp_path, approve=False)
    monkeypatch.setattr(run_eval, "harness_sha", lambda: "different")
    assert not run_eval.gate(tmp_path, approve=False)
