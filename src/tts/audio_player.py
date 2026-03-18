"""
Audio playback for VoiceAgentAI.
Plays WAV bytes or chunks (e.g. from Piper TTS).
"""
import io
import threading
from typing import Optional

# Prefer sounddevice for cross-platform; fallback to pyaudio + wave
try:
    import sounddevice as sd
    import soundfile as sf
    _USE_SOUNDDEVICE = True
except ImportError:
    _USE_SOUNDDEVICE = False


class AudioPlayer:
    """
    Play audio from WAV bytes. Non-blocking optional.
    """

    def __init__(self, sample_rate: Optional[int] = None):
        self.sample_rate = sample_rate or 22050
        self._lock = threading.Lock()

    def play_bytes(
        self,
        wav_bytes: bytes,
        block: bool = True,
    ) -> bool:
        """
        Play WAV bytes. Returns True if played successfully.
        If block=False, plays in background thread.
        """
        if not wav_bytes:
            return True
        if _USE_SOUNDDEVICE:
            return self._play_soundfile(wav_bytes, block=block)
        return self._play_wave_pyaudio(wav_bytes, block=block)

    def _play_soundfile(self, wav_bytes: bytes, block: bool) -> bool:
        try:
            data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            if block:
                sd.play(data, sr)
                sd.wait()
            else:
                def _run():
                    with self._lock:
                        sd.play(data, sr)
                        sd.wait()
                threading.Thread(target=_run, daemon=True).start()
            return True
        except Exception:
            return False

    def _play_wave_pyaudio(self, wav_bytes: bytes, block: bool) -> bool:
        try:
            import wave
            wav_io = io.BytesIO(wav_bytes)
            with wave.open(wav_io, "rb") as w:
                nch = w.getnchannels()
                sw = w.getsampwidth()
                fr = w.getframerate()
                nframes = w.getnframes()
                raw = w.readframes(nframes)
            import pyaudio
            pa = pyaudio.PyAudio()
            stream = pa.open(
                format=pa.get_format_from_width(sw),
                channels=nch,
                rate=fr,
                output=True,
            )

            def _do_play():
                stream.write(raw)
                stream.stop_stream()
                stream.close()
                pa.terminate()

            if block:
                _do_play()
            else:
                threading.Thread(target=_do_play, daemon=True).start()
            return True
        except Exception:
            return False

    def play_chunks(self, chunks, block_after: bool = True) -> bool:
        """Play a sequence of WAV chunks (concatenate then play)."""
        full = b"".join(chunks)
        return self.play_bytes(full, block=block_after)
