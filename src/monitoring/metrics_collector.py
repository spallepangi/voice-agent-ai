"""
Metrics collection for VoiceAgentAI.
Aggregates query latency, transcription latency, LLM latency,
tokens generated, system CPU/memory, and queries per minute.
"""
import time
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Deque, Optional

from .latency_tracker import LatencyTracker
from .system_metrics import get_cpu_usage, get_memory_usage, get_system_metrics


@dataclass
class QueryMetrics:
    query: str
    model: str
    latency_ms: float
    transcription_latency_ms: float
    llm_latency_ms: float
    tokens: int
    timestamp: float = field(default_factory=time.time)


class MetricsCollector:
    """
    Central metrics: query counts, latencies, tokens, QPM, system metrics.
    """

    def __init__(self, window_seconds: float = 3600):
        self.window_seconds = window_seconds
        self._queries: Deque[QueryMetrics] = deque()
        self._latency = LatencyTracker(max_samples=5000)
        self._lock = Lock()
        self._total_tokens = 0

    def record_query(
        self,
        query: str,
        model: str,
        latency_ms: float,
        transcription_latency_ms: float = 0,
        llm_latency_ms: float = 0,
        tokens: int = 0,
    ):
        with self._lock:
            self._queries.append(
                QueryMetrics(
                    query=query,
                    model=model,
                    latency_ms=latency_ms,
                    transcription_latency_ms=transcription_latency_ms,
                    llm_latency_ms=llm_latency_ms,
                    tokens=tokens,
                )
            )
            self._total_tokens += tokens
            self._latency.record(latency_ms, "total")
            if transcription_latency_ms > 0:
                self._latency.record(transcription_latency_ms, "transcription")
            if llm_latency_ms > 0:
                self._latency.record(llm_latency_ms, "llm")
        self._prune()

    def _prune(self):
        cutoff = time.time() - self.window_seconds
        with self._lock:
            while self._queries and self._queries[0].timestamp < cutoff:
                self._queries.popleft()

    def queries_per_minute(self) -> float:
        """Queries in last window, normalized to per-minute rate."""
        with self._lock:
            q = list(self._queries)
        if not q:
            return 0.0
        if self.window_seconds <= 0:
            return 0.0
        return len(q) / (self.window_seconds / 60.0)

    def total_queries(self) -> int:
        with self._lock:
            return len(self._queries)

    def total_tokens(self) -> int:
        with self._lock:
            return self._total_tokens

    def avg_latency_ms(self) -> float:
        return self._latency.get_avg_latency_ms("total")

    def avg_transcription_latency_ms(self) -> float:
        return self._latency.get_avg_latency_ms("transcription")

    def avg_llm_latency_ms(self) -> float:
        return self._latency.get_avg_latency_ms("llm")

    def get_latency_tracker(self) -> LatencyTracker:
        return self._latency

    def get_recent_queries(self, n: int = 100) -> list:
        with self._lock:
            return list(self._queries)[-n:]

    def get_system_snapshot(self) -> dict:
        return get_system_metrics()
