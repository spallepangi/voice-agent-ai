"""
Streaming LLM output for VoiceAgentAI.
Streams tokens as they are generated and forwards to TTS for reduced latency.
"""
from typing import AsyncGenerator, Callable, Generator, Optional

import requests


class StreamingLLM:
    """
    Stream tokens from Ollama and forward to optional callback (e.g. TTS).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "llama3",
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def stream_tokens(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
        token_callback: Optional[Callable[[str], None]] = None,
    ) -> Generator[str, None, None]:
        """
        Yield tokens as they are generated. Optionally call token_callback for each token.
        """
        model = model or self.default_model
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        with requests.post(
            self._url("/api/generate"),
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as r:
            r.raise_for_status()
            full = []
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    import json
                    data = json.loads(line)
                    piece = data.get("response", "")
                    if piece:
                        full.append(piece)
                        if token_callback:
                            token_callback(piece)
                        yield piece
                    if data.get("done", False):
                        break
                except Exception:
                    continue
            yield ""  # signal end if needed

    async def stream_tokens_async(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
        token_callback: Optional[Callable[[str], None]] = None,
    ) -> AsyncGenerator[str, None]:
        """Async version: stream tokens via httpx."""
        import httpx
        model = model or self.default_model
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json=payload,
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    try:
                        import json
                        data = json.loads(line)
                        piece = data.get("response", "")
                        if piece:
                            if token_callback:
                                token_callback(piece)
                            yield piece
                        if data.get("done", False):
                            break
                    except Exception:
                        continue
