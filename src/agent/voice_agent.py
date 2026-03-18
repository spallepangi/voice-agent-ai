"""
Voice agent controller for VoiceAgentAI.
Pipeline: Microphone -> Whisper -> LLM -> Piper TTS -> Audio playback.
Supports conversational memory.
"""
from typing import Callable, List, Optional

import numpy as np

from src.audio.audio_utils import WHISPER_SAMPLE_RATE
from src.audio.microphone_stream import MicrophoneStream
from src.stt.whisper_transcriber import WhisperTranscriber
from src.llm.ollama_client import OllamaClient
from src.llm.streaming_llm import StreamingLLM
from src.tts.piper_tts import PiperTTS
from src.tts.audio_player import AudioPlayer
from src.agent.conversation_manager import ConversationManager


class VoiceAgent:
    """
    End-to-end voice agent: capture -> transcribe -> LLM -> TTS -> play.
    """

    def __init__(
        self,
        whisper_model: str = "base",
        ollama_model: str = "llama3",
        conversation_system_prompt: Optional[str] = None,
        piper_model_path: Optional[str] = None,
        on_transcript: Optional[Callable[[str], None]] = None,
        on_response: Optional[Callable[[str], None]] = None,
    ):
        self.whisper = WhisperTranscriber(model_name=whisper_model)
        self.ollama = OllamaClient(default_model=ollama_model)
        self.streaming_llm = StreamingLLM(default_model=ollama_model)
        self.conversation = ConversationManager(system_prompt=conversation_system_prompt)
        self.tts = PiperTTS(model_path=piper_model_path)
        self.player = AudioPlayer()
        self.on_transcript = on_transcript
        self.on_response = on_response

    def process_audio_to_text(self, audio: np.ndarray) -> str:
        """Transcribe audio to text."""
        text, _ = self.whisper.transcribe(audio, sample_rate=WHISPER_SAMPLE_RATE)
        if self.on_transcript and text:
            self.on_transcript(text)
        return text

    def process_text_to_response(
        self,
        user_text: str,
        stream: bool = False,
        token_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Get LLM response for user text. Uses conversation history.
        If stream=True, token_callback is called per token; full response still returned.
        """
        prompt = self.conversation.build_prompt(user_text)
        if stream and token_callback:
            full = []
            for token in self.streaming_llm.stream_tokens(
                prompt,
                token_callback=token_callback,
            ):
                if token:
                    full.append(token)
            response = "".join(full)
        else:
            result = self.ollama.generate_response(prompt)
            response = result["response"]
        self.conversation.add_user(user_text)
        self.conversation.add_assistant(response)
        if self.on_response and response:
            self.on_response(response)
        return response

    def speak(self, text: str, block: bool = True) -> bool:
        """Convert text to speech and play."""
        if not text.strip():
            return True
        wav = self.tts.text_to_audio_bytes(text)
        if not wav:
            return False
        return self.player.play_bytes(wav, block=block)

    def process_voice_turn(
        self,
        audio_chunks: List[np.ndarray],
        stream_tts: bool = False,
    ) -> str:
        """
        Full turn: chunks -> transcribe -> LLM -> TTS -> play.
        Returns assistant text response.
        """
        if not audio_chunks:
            return ""
        audio = np.concatenate([c.astype(np.float32) for c in audio_chunks])
        user_text = self.process_audio_to_text(audio)
        if not user_text:
            return ""
        response = self.process_text_to_response(user_text, stream=False)
        self.speak(response, block=True)
        return response

    def clear_memory(self):
        """Reset conversation history."""
        self.conversation.clear()
