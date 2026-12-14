"""Latency instrumentation: per-turn timers + Prometheus histograms."""

import time
from dataclasses import dataclass, field

from prometheus_client import Counter, Histogram

_BUCKETS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)

STT_SECONDS = Histogram("nova_stt_seconds", "Speech-to-text duration", buckets=_BUCKETS)
LLM_TTFT_SECONDS = Histogram("nova_llm_ttft_seconds", "LLM time to first text token", buckets=_BUCKETS)
TTS_FIRST_SECONDS = Histogram("nova_tts_first_chunk_seconds", "TTS time for first sentence", buckets=_BUCKETS)
FIRST_AUDIO_SECONDS = Histogram(
    "nova_time_to_first_audio_seconds", "End of user speech -> first assistant audio", buckets=_BUCKETS
)
TURNS = Counter("nova_turns_total", "Completed conversation turns", ["outcome"])
TOOL_CALLS = Counter("nova_tool_calls_total", "Tool invocations", ["tool", "status"])
SPECULATION = Counter(
    "nova_speculation_total",
    "Speculative turns started at a pause",
    ["outcome"],  # hit | miss | cancelled
)
ROUTES = Counter("nova_routes_total", "Turns per specialist chosen by the router", ["agent", "method"])
ROUTER_SECONDS = Histogram(
    "nova_router_seconds", "Intent routing time", buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05)
)
BACKGROUND_TASKS = Counter("nova_background_tasks_total", "Background sub-agent tasks", ["agent", "status"])
PARTIALS = Counter("nova_stt_partials_total", "Live partial transcripts sent")


@dataclass
class TurnTimer:
    """Collects timestamps for one turn. All values are milliseconds from `start`."""

    start: float = field(default_factory=time.perf_counter)
    marks: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> float:
        """Record `name` once (first occurrence wins) and return elapsed ms."""
        if name not in self.marks:
            self.marks[name] = (time.perf_counter() - self.start) * 1000
        return self.marks[name]

    def since(self, name: str) -> float:
        return (time.perf_counter() - self.start) * 1000 - self.marks.get(name, 0.0)

    def summary(self) -> dict[str, float]:
        return {k: round(v, 1) for k, v in self.marks.items()}
