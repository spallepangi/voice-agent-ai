"""
Trace management for VoiceAgentAI.
Tracks end-to-end request flow and stages for observability.
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class TraceSpan:
    name: str
    start: float
    end: float
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.end - self.start) * 1000


class TraceManager:
    """
    Simple request trace: record spans and produce trace dict for logging.
    """

    def __init__(self):
        self._spans: list = []
        self._start_time: Optional[float] = None

    def start(self):
        self._start_time = time.perf_counter()
        self._spans = []

    def span(self, name: str, start: float, end: float, meta: Optional[Dict] = None):
        self._spans.append(
            TraceSpan(name=name, start=start, end=end, meta=meta or {})
        )

    def add_span(self, name: str, duration_ms: float, meta: Optional[Dict] = None):
        end = time.perf_counter()
        start = end - (duration_ms / 1000.0)
        self.span(name, start, end, meta=meta)

    def total_duration_ms(self) -> float:
        if not self._start_time:
            return 0.0
        return (time.perf_counter() - self._start_time) * 1000

    def to_dict(self) -> dict:
        return {
            "total_ms": self.total_duration_ms(),
            "spans": [
                {
                    "name": s.name,
                    "duration_ms": s.duration_ms,
                    "meta": s.meta,
                }
                for s in self._spans
            ],
        }
