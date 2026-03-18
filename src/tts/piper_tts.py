"""
Piper TTS for VoiceAgentAI.
Converts text to audio and streams audio chunks. Runs Piper via subprocess.
No API keys required; uses local Piper binary or Python piper-tts.
"""
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Generator, List, Optional

# Default: use piper from PATH or assume user installs piper
# Alternative: pip install piper-tts (Python package)
PIPER_DEFAULT_MODEL_ENV = "PIPER_MODEL_PATH"


def _find_piper() -> Optional[str]:
    """Locate piper binary (piper or piper_tts)."""
    for name in ("piper", "piper_tts"):
        path = _which(name)
        if path:
            return path
    return None


def _which(cmd: str) -> Optional[str]:
    """Simple which."""
    path = os.environ.get("PATH", "")
    for folder in path.split(os.pathsep):
        p = os.path.join(folder, cmd)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


class PiperTTS:
    """
    Text-to-speech using Piper. Converts text to WAV and yields chunks.
    If Piper binary is not found, yields empty chunks and logs warning.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        piper_bin: Optional[str] = None,
        sample_rate: int = 22050,
    ):
        self.model_path = model_path or os.environ.get(PIPER_DEFAULT_MODEL_ENV)
        self.piper_bin = piper_bin or _find_piper()
        self.sample_rate = sample_rate

    def _run_piper_to_file(self, text: str, out_path: str) -> bool:
        """Run Piper to generate WAV file. Returns True on success."""
        if not self.piper_bin:
            return False
        if not self.model_path or not os.path.isfile(self.model_path):
            return False
        cmd = [
            self.piper_bin,
            "--model", self.model_path,
            "--output_file", out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=30,
            )
            return proc.returncode == 0 and os.path.isfile(out_path)
        except Exception:
            return False

    def text_to_audio_bytes(self, text: str) -> bytes:
        """Convert text to WAV bytes. Returns empty bytes if Piper unavailable."""
        if not text.strip():
            return b""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
        try:
            if not self._run_piper_to_file(text, tmp):
                return b""
            with open(tmp, "rb") as f:
                return f.read()
        finally:
            if os.path.isfile(tmp):
                os.unlink(tmp)

    def text_to_audio_chunks(
        self,
        text: str,
        chunk_size: int = 4096,
    ) -> Generator[bytes, None, None]:
        """Convert text to audio and yield WAV chunks."""
        data = self.text_to_audio_bytes(text)
        for i in range(0, len(data), chunk_size):
            yield data[i : i + chunk_size]

    def synthesize(self, text: str) -> Optional[bytes]:
        """Synthesize full audio. Returns WAV bytes or None."""
        out = self.text_to_audio_bytes(text)
        return out if out else None

    def stream_sentences(
        self,
        sentences: List[str],
        chunk_size: int = 4096,
    ) -> Generator[bytes, None, None]:
        """Synthesize each sentence and yield chunks (for streaming TTS)."""
        for sent in sentences:
            for chunk in self.text_to_audio_chunks(sent, chunk_size):
                yield chunk
