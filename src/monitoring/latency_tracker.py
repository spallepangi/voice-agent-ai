"""
Latency tracking for VoiceAgentAI.
Tracks query, transcription, and LLM latencies.
"""
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

from threading import Lock


@dataclass
class LatencySample:
    ts: float
    latency_ms: float
    stage: str  # "transcription" | "llm" | "tts" | "total"


class LatencyTracker:
    """
    Thread-safe latency tracking with rolling window for metrics.
    """

    def __init__(self, max_samples: int = 1000):
        self._max = max_samples
        self._samples: Deque[LatencySample] = deque(maxlen=max_samples)
        self._lock = Lock()

    def record(self, latency_ms: float, stage: str):
        with self._lock:
            self._samples.append(
                LatencySample(ts=time.time(), latency_ms=latency_ms, stage=stage)
            )

    def get_recent(self, stage: Optional[str] = None, n: int = 100) -> list:
        with self._lock:
            samples = list(self._samples)
        if stage:
            samples = [s for s in samples if s.stage == stage]
        return samples[-n:]

    def get_avg_latency_ms(self, stage: Optional[str] = None) -> float:
        with self._lock:
            samples = list(self._samples)
        if stage:
            samples = [s for s in samples if s.stage == stage]
        if not samples:
            return 0.0
        return sum(s.latency_ms for s in samples) / len(samples)

    def get_p99_latency_ms(self, stage: Optional[str] = None) -> float:
        with self._lock:
            samples = list(self._samples)
        if stage:
            samples = [s for s in samples if s.stage == stage]
        if not samples:
            return 0.0
        sorted_lat = sorted(s.latency_ms for s in samples)
        idx = int(len(sorted_lat) * 0.99) - 1
        idx = max(0, idx)
        return sorted_lat[idx]

    def count(self, stage: Optional[str] = None) -> int:
        with self._lock:
            samples = list(self._samples)
        if stage:
            samples = [s for s in samples if s.stage == stage]
        return len(samples)
