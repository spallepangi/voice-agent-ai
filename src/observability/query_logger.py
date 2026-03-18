"""
Query logging for VoiceAgentAI.
Logs every interaction to logs/voice_queries.json.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from threading import Lock

# Default log file: project_root/logs/voice_queries.json (project root = parent of src)
DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent.parent / "logs" / "voice_queries.json"


class QueryLogger:
    """
    Append-only JSON lines or JSON array log for voice queries.
    """

    def __init__(self, log_path: Optional[Path] = None):
        self.log_path = Path(log_path or DEFAULT_LOG_PATH)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._entries: list = []
        self._load_existing()

    def _load_existing(self):
        if self.log_path.exists():
            try:
                with open(self.log_path, "r") as f:
                    content = f.read().strip()
                    if content:
                        self._entries = json.loads(content)
                    else:
                        self._entries = []
            except Exception:
                self._entries = []

    def log(
        self,
        query: str,
        model: str,
        latency_ms: float,
        tokens: int = 0,
        response_preview: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        entry = {
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "query": query,
            "model": model,
            "latency_ms": round(latency_ms, 2),
            "tokens": tokens,
            "response_preview": (response_preview or "")[:200],
            **(extra or {}),
        }
        with self._lock:
            self._entries.append(entry)
            self._flush()

    def _flush(self):
        try:
            with open(self.log_path, "w") as f:
                json.dump(self._entries, f, indent=2)
        except Exception:
            pass

    def get_recent(self, n: int = 100) -> list:
        with self._lock:
            return list(self._entries[-n:])
