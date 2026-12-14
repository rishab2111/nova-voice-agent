"""Zero-round-trip intent router.

An LLM router would add a full model call (hundreds of ms) before NOVA could
start answering. Instead each utterance is embedded locally (bge-small on ONNX,
~5 ms) and compared with example utterances for every specialist; a few
high-precision keyword cues break near-ties. Without an embedder (tests, memory
disabled) the keyword cues alone decide.
"""

import re
import time
from dataclasses import dataclass

import numpy as np

from app.memory.embeddings import Embedder

EXAMPLES: dict[str, list[str]] = {
    "system": [
        "open youtube",
        "launch spotify",
        "open notepad",
        "turn the volume down",
        "mute the sound",
        "pause the music",
        "skip this song",
        "set a timer for ten minutes",
        "set a five minute timer for tea",
        "how much battery do I have",
        "what's my CPU usage",
        "is my laptop plugged in",
        "open my downloads folder",
        "go to github.com",
        "next track",
        "take a screenshot of my screen",
    ],
    "research": [
        "what's the latest news on AI",
        "who won the cricket match yesterday",
        "compare the iPhone and the Pixel cameras",
        "research the best laptops for students",
        "explain how black holes form",
        "what is the population of Japan",
        "what's the weather in Mumbai",
        "give me a deep dive on quantum computing",
        "what's the price of bitcoin today",
        "summarise the history of the Roman empire",
        "find reviews of the new Tesla",
        "how does inflation work",
        "what does my capstone document say about the budget",
        "who is the CEO of Microsoft",
        "write me a report on renewable energy trends",
    ],
    "coding": [
        "what does this error mean",
        "why is my python code crashing",
        "how do I reverse a list in javascript",
        "explain this function on my screen",
        "fix the bug in my code",
        "what's the difference between let and const",
        "how do I center a div",
        "review my pull request",
        "my react component keeps re-rendering",
        "write a SQL query to find duplicate emails",
        "what does this stack trace mean",
        "how do I undo my last git commit",
        "explain async await in python",
        "my build is failing with a type error",
        "what's wrong with this regex",
    ],
    "general": [
        "hi how are you",
        "tell me a joke",
        "thank you",
        "good morning",
        "remember that my exam is on friday",
        "what's my favourite colour",
        "help me plan my day",
        "what should I cook for dinner",
        "I'm feeling stressed today",
        "what can you do",
        "write a short poem about rain",
        "what did I tell you about my sister",
        "give me a motivational quote",
        "let's talk about something fun",
        "translate good night into hindi",
    ],
}

# High-precision cues (checked as whole words).
CUES: dict[str, re.Pattern] = {
    "system": re.compile(
        r"\b(open|launch|close|volume|mute|unmute|pause|resume|skip|next track|timer|alarm|battery|cpu|ram|"
        r"plugged in|brightness|shutdown|restart)\b",
        re.I,
    ),
    "coding": re.compile(
        r"\b(code|coding|bug|error|exception|stack ?trace|traceback|function|compile[rd]?|python|javascript|"
        r"typescript|java|react|node|regex|sql|git|commit|pull request|debug|refactor|api|div|css|html|"
        r"variable|syntax)\b",
        re.I,
    ),
    "research": re.compile(
        r"\b(research|latest|news|compare|comparison|deep dive|report on|history of|who (is|was|won)|"
        r"price of|reviews?|statistics|weather|population|explain how|how does)\b",
        re.I,
    ),
}

# Chosen by leave-one-out cross-validation over EXAMPLES (scripts/eval_router.py --tune),
# never on the held-out test set.
CUE_BONUS = 0.1  # LOO 95.1%
MIN_SCORE = 0.55  # below this nothing is a clear match -> general (a safe fallback: it can do everything)


@dataclass
class Route:
    agent: str
    confidence: float  # best score, or 1.0/0.0 for cue-only routing
    ms: float
    method: str  # "semantic" | "cues" | "default"
    scores: dict[str, float]


class Router:
    def __init__(
        self, embedder: Embedder | None = None, min_score: float = MIN_SCORE, cue_bonus: float = CUE_BONUS
    ):
        self.embedder = embedder
        self.min_score, self.cue_bonus = min_score, cue_bonus
        self._labels: list[str] = []
        self._matrix: np.ndarray | None = None
        if embedder is not None:
            texts = [t for label, ex in EXAMPLES.items() for t in ex]
            self._labels = [label for label, ex in EXAMPLES.items() for _ in ex]
            self._matrix = embedder.embed(texts)

    def route(self, text: str) -> Route:
        t0 = time.perf_counter()
        cues = {label for label, rx in CUES.items() if rx.search(text)}
        if self._matrix is None or self.embedder is None:
            agent = _cue_only(cues)
            return Route(agent, 1.0 if cues else 0.0, _ms(t0), "cues" if cues else "default", {})

        sims = self._matrix @ self.embedder.embed([text])[0]
        agent, scores = self.decide(sims, cues)
        return Route(
            agent, round(scores[agent], 3), _ms(t0), "semantic", {k: round(v, 3) for k, v in scores.items()}
        )

    def decide(
        self, sims: np.ndarray, cues: set[str], exclude: int | None = None
    ) -> tuple[str, dict[str, float]]:
        """Score each specialist: mean of its two most similar examples, plus a bonus for a keyword cue."""
        scores: dict[str, float] = {}
        for label in EXAMPLES:
            idx = [i for i, lab in enumerate(self._labels) if lab == label and i != exclude]
            top = np.sort(sims[idx])[::-1][:2]
            scores[label] = float(top.mean()) + (self.cue_bonus if label in cues else 0.0)
        agent = max(scores, key=scores.__getitem__)
        if scores[agent] < self.min_score:
            agent = "general"
        return agent, scores


def _cue_only(cues: set[str]) -> str:
    for label in ("coding", "system", "research"):  # most specific first
        if label in cues:
            return label
    return "general"


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)
