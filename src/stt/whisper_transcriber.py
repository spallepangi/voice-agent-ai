"""
Whisper-based speech-to-text for VoiceAgentAI.
Loads model locally, converts streaming/buffered audio to text,
returns partial transcripts and measures transcription latency.
"""
import time
from typing import List, Optional, Tuple

import numpy as np

from src.audio.audio_utils import WHISPER_SAMPLE_RATE


class WhisperTranscriber:
    """
    Local Whisper STT. Supports full-segment transcription and latency measurement.
    """

    def __init__(
        self,
        model_name: str = "base",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self._model = None
        self._device = device

    def _ensure_model(self):
        if self._model is not None:
            return
        import whisper
        self._model = whisper.load_model(
            self.model_name,
            device=self._device,
        )

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = WHISPER_SAMPLE_RATE,
        language: Optional[str] = None,
    ) -> Tuple[str, float]:
        """
        Transcribe audio to text. Returns (text, latency_ms).
        """
        self._ensure_model()
        if sample_rate != WHISPER_SAMPLE_RATE:
            from src.audio.audio_utils import resample
            audio = resample(audio, sample_rate, WHISPER_SAMPLE_RATE)

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        t0 = time.perf_counter()
        result = self._model.transcribe(
            audio,
            language=language,
            fp16=False,
            task="transcribe",
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        text = (result.get("text") or "").strip()
        return text, latency_ms

    def transcribe_bytes(
        self,
        raw_pcm: bytes,
        sample_rate: int = WHISPER_SAMPLE_RATE,
        sample_width: int = 2,
    ) -> Tuple[str, float]:
        """Transcribe raw PCM bytes. Returns (text, latency_ms)."""
        from src.audio.audio_utils import frames_to_numpy
        audio = frames_to_numpy(raw_pcm, sample_width=sample_width, dtype=np.float32)
        return self.transcribe(audio, sample_rate=sample_rate)

    def transcribe_streaming_buffer(
        self,
        chunks: List[np.ndarray],
        sample_rate: int = WHISPER_SAMPLE_RATE,
    ) -> Tuple[str, float]:
        """
        Transcribe a list of buffered chunks (concatenated).
        Returns (full transcript, latency_ms). Use for "partial" by calling
        on growing buffer and taking last segment.
        """
        if not chunks:
            return "", 0.0
        audio = np.concatenate([c.astype(np.float32) for c in chunks])
        return self.transcribe(audio, sample_rate=sample_rate)

    def get_partial_transcript(
        self,
        audio_buffer: np.ndarray,
        sample_rate: int = WHISPER_SAMPLE_RATE,
    ) -> Tuple[str, float]:
        """
        Get transcript for current buffer (e.g. for real-time partials).
        Returns (partial_text, latency_ms).
        """
        return self.transcribe(audio_buffer, sample_rate=sample_rate)
