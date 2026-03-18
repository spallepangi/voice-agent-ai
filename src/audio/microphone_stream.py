"""
Real-time microphone streaming for VoiceAgentAI.
Captures live audio, chunks frames, and streams to transcription pipeline.
"""
import io
import queue
import threading
from typing import Callable, Generator, Optional

import numpy as np

from .audio_utils import (
    CHUNK_DURATION_SEC,
    DEFAULT_MIC_SAMPLE_RATE,
    frames_to_numpy,
    chunk_size_for_duration,
)


class MicrophoneStream:
    """
    Captures live microphone audio and yields chunked frames
    for real-time streaming to the transcription pipeline.
    """

    def __init__(
        self,
        rate: int = DEFAULT_MIC_SAMPLE_RATE,
        chunk_duration_sec: float = CHUNK_DURATION_SEC,
        channels: int = 1,
        chunk_callback: Optional[Callable[[bytes], None]] = None,
    ):
        self.rate = rate
        self.chunk_duration_sec = chunk_duration_sec
        self.channels = channels
        self.chunk_callback = chunk_callback
        self._chunk_bytes = chunk_size_for_duration(
            rate, chunk_duration_sec, channels
        )
        self._stream: Optional[object] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._audio_queue: queue.Queue = queue.Queue()

    def _open_stream(self):
        try:
            import pyaudio
        except ImportError:
            raise ImportError(
                "pyaudio is required for microphone capture. "
                "Install with: pip install pyaudio"
            )
        pa = pyaudio.PyAudio()
        self._stream = pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self._chunk_bytes // 2,  # frames = samples
        )
        return pa

    def _capture_loop(self):
        """Background thread: read chunks and put in queue / callback."""
        pa = None
        try:
            pa = self._open_stream()
            while self._running and self._stream:
                try:
                    data = self._stream.read(
                        self._chunk_bytes // 2,
                        exception_on_overflow=False,
                    )
                    if not data:
                        break
                    self._audio_queue.put(data)
                    if self.chunk_callback:
                        self.chunk_callback(data)
                except Exception:
                    if self._running:
                        raise
                    break
        finally:
            if self._stream:
                try:
                    self._stream.stop_stream()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            if pa:
                try:
                    pa.terminate()
                except Exception:
                    pass

    def start(self) -> "MicrophoneStream":
        """Start capturing microphone audio."""
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Stop capture and release resources."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def read_chunk(self, timeout: Optional[float] = None) -> Optional[bytes]:
        """Read one chunk of audio (blocking with optional timeout)."""
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def read_chunk_numpy(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Read one chunk as float32 numpy array."""
        raw = self.read_chunk(timeout=timeout)
        if raw is None:
            return None
        return frames_to_numpy(raw, sample_width=2, dtype=np.float32)

    def stream_chunks(self) -> Generator[bytes, None, None]:
        """Generator that yields audio chunks until stopped."""
        self.start()
        try:
            while self._running:
                chunk = self.read_chunk(timeout=0.5)
                if chunk is not None:
                    yield chunk
        finally:
            self.stop()

    def stream_chunks_numpy(self) -> Generator[np.ndarray, None, None]:
        """Generator that yields float32 numpy chunks until stopped."""
        for chunk in self.stream_chunks():
            yield frames_to_numpy(chunk, sample_width=2, dtype=np.float32)

    @property
    def is_running(self) -> bool:
        return self._running
