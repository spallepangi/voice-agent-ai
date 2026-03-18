"""
Ollama client for VoiceAgentAI.
Local LLM inference with supported models: llama3, mistral, gemma.
Measures response latency and tokens generated.
"""
import time
from typing import Any, Dict, List, Optional

import requests


OLLAMA_BASE = "http://localhost:11434"
SUPPORTED_MODELS = ("llama3", "mistral", "gemma")


class OllamaClient:
    """
    Client for local Ollama API. generate_response with latency and token tracking.
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE,
        default_model: str = "llama3",
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def list_models(self) -> List[str]:
        """List available models."""
        try:
            r = requests.get(self._url("/api/tags"), timeout=10)
            r.raise_for_status()
            data = r.json()
            return [m.get("name", "").split(":")[0] for m in data.get("models", [])]
        except Exception:
            return []

    def generate_response(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate a single response (no streaming). Returns dict with:
        - response: str
        - latency_ms: float
        - tokens: int (evaluation_count from Ollama)
        """
        model = model or self.default_model
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system
        if max_tokens is not None:
            payload["options"] = payload.get("options", {})
            payload["options"]["num_predict"] = max_tokens

        t0 = time.perf_counter()
        r = requests.post(
            self._url("/api/generate"),
            json=payload,
            timeout=self.timeout,
        )
        r.raise_for_status()
        data = r.json()
        latency_ms = (time.perf_counter() - t0) * 1000
        text = data.get("response", "")
        tokens = data.get("eval_count") or 0
        return {
            "response": text,
            "latency_ms": latency_ms,
            "tokens": tokens,
            "model": model,
        }

    def health(self) -> bool:
        """Check if Ollama is reachable."""
        try:
            r = requests.get(self._url("/api/tags"), timeout=5)
            return r.status_code == 200
        except Exception:
            return False
