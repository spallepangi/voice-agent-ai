"""
Audio utilities for VoiceAgentAI.
Sample rate normalization, chunk sizing, and format conversion.
"""
import numpy as np
from typing import Optional


# Default sample rate for Whisper (16 kHz)
WHISPER_SAMPLE_RATE = 16000
# Typical microphone sample rate
DEFAULT_MIC_SAMPLE_RATE = 16000
# Chunk duration in seconds for streaming
CHUNK_DURATION_SEC = 0.5
# Bytes per sample (16-bit = 2)
BYTES_PER_SAMPLE = 2


def frames_to_numpy(
    raw_bytes: bytes,
    sample_width: int = 2,
    dtype: type = np.float32,
) -> np.ndarray:
    """Convert raw PCM bytes to numpy float array (normalized -1 to 1)."""
    if sample_width == 2:
        arr = np.frombuffer(raw_bytes, dtype=np.int16)
    else:
        arr = np.frombuffer(raw_bytes, dtype=np.int8)
    arr = arr.astype(dtype) / (2 ** (8 * sample_width - 1))
    return arr


def numpy_to_bytes(samples: np.ndarray, dtype: type = np.int16) -> bytes:
    """Convert float numpy array to PCM bytes."""
    if samples.dtype != dtype:
        scale = np.iinfo(dtype).max
        samples = (samples * scale).astype(dtype)
    return samples.tobytes()


def resample(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Simple linear interpolation resampling."""
    if orig_sr == target_sr:
        return audio
    duration = len(audio) / orig_sr
    target_len = int(duration * target_sr)
    indices = np.linspace(0, len(audio) - 1, target_len)
    return np.interp(indices, np.arange(len(audio)), audio).astype(audio.dtype)


def chunk_size_for_duration(
    sample_rate: int,
    duration_sec: float,
    channels: int = 1,
    sample_width: int = 2,
) -> int:
    """Return number of bytes per chunk for given duration."""
    samples_per_chunk = int(sample_rate * duration_sec * channels)
    return samples_per_chunk * sample_width


def compute_rms(audio: np.ndarray) -> float:
    """Root mean square energy of audio segment."""
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio ** 2)))
