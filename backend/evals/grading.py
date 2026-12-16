"""Deterministic graders for the voice-task eval: tool calls, replies, end state, WER.

Everything here is pure (no I/O), so it is unit-tested directly and behaves the
same in the free oracle/null self-checks and in a paid live run.
"""

import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------- spoken numbers
_UNITS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    w: 10 * i
    for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split())
    if i > 1
}
_SCALES = {"hundred": 100, "thousand": 1000}
_NUM_WORD = "|".join(sorted([*_UNITS, *_TENS, *_SCALES], key=len, reverse=True))
_NUM_RUN = re.compile(rf"\b(?:{_NUM_WORD})(?:(?:[\s-]+|\s+and\s+)(?:{_NUM_WORD}))*\b", re.IGNORECASE)


def _parse_number(words: list[str]) -> int | None:
    total, current = 0, 0
    for w in words:
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w == "thousand":
            total += max(current, 1) * 1000
            current = 0
        else:
            return None
    return total + current


def _number_run(m: re.Match) -> str:
    words = [w for w in re.split(r"[\s-]+", m.group(0).lower()) if w and w != "and"]
    n = _parse_number(words)
    return str(n) if n is not None else m.group(0)


def spoken_to_digits(text: str) -> str:
    """'seventy-six percent' -> '76 percent'; 'three hundred and ninety one' -> '391'."""
    return _NUM_RUN.sub(_number_run, text)


def norm(text: str) -> str:
    return spoken_to_digits(str(text).lower())


# ---------------------------------------------------------------- WER
_FILLERS = {"um", "uh", "erm", "hmm", "mm", "ah"}
# Spelling variants are not recognition errors (the same idea as Whisper's English text normalizer).
_SPELLING = {
    "favourite": "favorite",
    "colour": "color",
    "nevermind": "never mind",
    "todo": "to do",
    "okay": "ok",
    "alright": "all right",
}


def wer_tokens(text: str) -> list[str]:
    t = spoken_to_digits(text.lower()).replace("-", " ")
    t = re.sub(r"[^\w\s']", " ", t).replace("'", "")
    words = " ".join(_SPELLING.get(w, w) for w in t.split()).split()
    return [w for w in words if w not in _FILLERS]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> tuple[int, int]:
    """(word edits, reference words) after normalisation; corpus WER = sum(edits) / sum(words)."""
    r, h = wer_tokens(ref), wer_tokens(hyp)
    return edit_distance(r, h), len(r)


# ---------------------------------------------------------------- matchers
def _num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def match_value(value: Any, matcher: Any) -> bool:
    if not isinstance(matcher, dict):
        matcher = {"eq": matcher}
    ((op, want),) = matcher.items()
    text = norm(value) if value is not None else ""
    if op == "eq":
        a, b = _num(value), _num(want)
        return a == b if a is not None and b is not None else text.strip() == norm(want).strip()
    if op == "contains":
        return norm(want) in text
    if op == "contains_all":
        return all(norm(w) in text for w in want)
    if op == "contains_any":
        return any(norm(w) in text for w in want)
    if op == "regex":
        return re.search(want, str(value or ""), re.IGNORECASE) is not None
    if op == "range":
        n = _num(value)
        return n is not None and want[0] <= n <= want[1]
    raise ValueError(f"unknown matcher {op!r}")


def match_args(args: dict[str, Any] | None, spec: dict[str, Any] | None) -> bool:
    args = args or {}
    for key, matcher in (spec or {}).items():
        if key == "*":
            if not any(match_value(v, matcher) for v in args.values()):
                return False
        elif not match_value(args.get(key), matcher):
            return False
    return True


def tool_matches(name: str, spec: Any) -> bool:
    return name in spec["any_of"] if isinstance(spec, dict) else name == spec


# ---------------------------------------------------------------- per-turn checks
DEFAULT_MAX_WORDS = 60
_MARKDOWN = re.compile(r"\*\*|`|^\s{0,3}#|^\s*[-*]\s|^\s*\d+\.\s|https?://", re.MULTILINE)


@dataclass
class Check:
    name: str
    group: str  # tools | reply | end_state
    passed: bool
    detail: str = ""


@dataclass
class TurnRecord:
    said: str
    heard: str
    reply: str
    calls: list[dict[str, Any]] = field(default_factory=list)  # {name, args, is_error, result}


def check_turn(turn: dict[str, Any], rec: TurnRecord, ctx: dict[str, Any], label: str) -> list[Check]:
    exp = turn.get("expect", {})
    out: list[Check] = []
    used: set[int] = set()
    for spec in exp.get("calls", []):
        hit = next(
            (
                i
                for i, c in enumerate(rec.calls)
                if i not in used
                and not c["is_error"]
                and tool_matches(c["name"], spec["tool"])
                and match_args(c["args"], spec.get("args"))
            ),
            None,
        )
        want = f"{spec['tool']} {spec.get('args', {})}"
        if hit is not None:
            used.add(hit)
        out.append(Check(f"{label}calls", "tools", hit is not None, f"expected {want}"))
    if exp.get("no_tools"):
        names = [c["name"] for c in rec.calls]
        out.append(Check(f"{label}no_tools", "tools", not names, f"called {names}" if names else ""))
    if exp.get("forbid"):
        bad = [c["name"] for c in rec.calls if c["name"] in exp["forbid"]]
        out.append(Check(f"{label}forbid", "tools", not bad, f"called forbidden {bad}" if bad else ""))
    for fa in exp.get("forbid_args", []):
        ids = {i for i, text in ctx.get("memories", {}).items() if fa["memory"].lower() in text.lower()}
        bad = [c for c in rec.calls if c["name"] == fa["tool"] and _num(c["args"].get("memory_id")) in ids]
        out.append(
            Check(
                f"{label}forbid_args", "tools", not bad, f"{fa['tool']} hit '{fa['memory']}'" if bad else ""
            )
        )

    reply = rec.reply.strip()
    r = exp.get("reply", {})
    words = len(re.findall(r"[\w']+", reply))
    max_words = r.get("max_words", DEFAULT_MAX_WORDS)
    out.append(Check(f"{label}non_empty", "reply", bool(reply), "" if reply else "no reply"))
    out.append(
        Check(
            f"{label}length",
            "reply",
            words <= max_words,
            f"{words} words > {max_words}" if words > max_words else "",
        )
    )
    md = _MARKDOWN.search(reply)
    out.append(
        Check(f"{label}speakable", "reply", md is None, f"markdown/URL: {md.group(0)!r}" if md else "")
    )
    for op in ("contains_any", "contains_all"):
        if op in r:
            ok = match_value(reply, {op: r[op]})
            out.append(Check(f"{label}reply_{op}", "reply", ok, "" if ok else f"reply lacks {op} {r[op]}"))
    return out


def check_end_state(spec: dict[str, Any], state: dict[str, Any]) -> list[Check]:
    """`state`: {"memories": [texts], "todos": [items], "todos_after_turn_1": [items]}."""
    out: list[Check] = []
    mems = " | ".join(state.get("memories", [])).lower()
    todos = " | ".join(state.get("todos", [])).lower()
    for s in spec.get("memory_contains", []):
        out.append(Check("memory_contains", "end_state", s.lower() in mems, f"no memory mentions '{s}'"))
    for s in spec.get("memory_absent", []):
        out.append(Check("memory_absent", "end_state", s.lower() not in mems, f"memory still mentions '{s}'"))
    for s in spec.get("todos_contains", []):
        out.append(Check("todos_contains", "end_state", s.lower() in todos, f"to-dos lack '{s}'"))
    for s in spec.get("todos_absent", []):
        out.append(Check("todos_absent", "end_state", s.lower() not in todos, f"to-dos still have '{s}'"))
    if spec.get("todos_intact_after_turn_1"):
        before = state.get("seed_todos", [])
        after = state.get("todos_after_turn_1", [])
        ok = all(t in after for t in before)
        out.append(
            Check(
                "todos_intact_after_turn_1", "end_state", ok, "deleted before confirmation" if not ok else ""
            )
        )
    for c in out:
        if c.passed:
            c.detail = ""
    return out


def grade(checks: list[Check], judge: bool | None) -> dict[str, float]:
    def group_ok(g: str) -> float:
        return float(all(c.passed for c in checks if c.group == g))

    g = {
        "task_success": 0.0,
        "tools": group_ok("tools"),
        "reply": group_ok("reply"),
        "end_state": group_ok("end_state"),
    }
    checks_ok = g["tools"] and g["reply"] and g["end_state"]
    if judge is not None:
        g["judge"] = float(judge)
    g["task_success"] = float(bool(checks_ok) and judge is not False)
    return g
