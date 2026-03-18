"""
Streamlit voice UI for VoiceAgentAI.
Start/stop microphone recording, live transcript, model response, audio playback, monitoring charts.
"""
import io
import time
from pathlib import Path

import soundfile as sf
import streamlit as st
import pandas as pd

# Add project root to path
import sys
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from st_audiorec import st_audiorec

from src.agent.voice_agent import VoiceAgent
from src.monitoring.metrics_collector import MetricsCollector
from src.monitoring.system_metrics import get_system_metrics
from src.dashboard.metrics_dashboard import get_metrics_data


def wav_bytes_to_numpy(wav_bytes: bytes):
    """Load WAV bytes (e.g. from browser recorder) to float32 mono numpy array and sample rate."""
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr


def main():
    st.set_page_config(page_title="VoiceAgentAI", page_icon="🎙️", layout="wide")
    st.title("VoiceAgentAI — Voice Assistant")

    if "agent" not in st.session_state:
        st.session_state.agent = VoiceAgent(ollama_model="llama3")
    if "metrics" not in st.session_state:
        st.session_state.metrics = MetricsCollector()
    if "transcript" not in st.session_state:
        st.session_state.transcript = ""
    if "response" not in st.session_state:
        st.session_state.response = ""

    agent = st.session_state.agent
    metrics = st.session_state.metrics

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎤 Record your question")
        st.markdown(
            "**▶ Start** — click the microphone below to begin recording.  "
            "**⏹ Stop** — click it again to stop. We then transcribe and answer."
        )
        wav_audio_data = st_audiorec()

        # Only process when we have new audio: component returns same recording on every
        # rerun, so we must skip if we already processed this exact recording.
        if wav_audio_data is not None:
            audio_hash = hash(wav_audio_data)
            if st.session_state.get("last_processed_audio_hash") != audio_hash:
                st.session_state["last_processed_audio_hash"] = audio_hash
                with st.spinner("Transcribing..."):
                    try:
                        audio_array, sample_rate = wav_bytes_to_numpy(wav_audio_data)
                        transcript_text, _ = agent.whisper.transcribe(
                            audio_array, sample_rate=int(sample_rate)
                        )
                        st.session_state.transcript = transcript_text
                        if transcript_text.strip():
                            st.session_state.query_from_voice = transcript_text.strip()
                            st.session_state.auto_submit_voice = True
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")
                        st.session_state.query_from_voice = None
                st.rerun()

        st.subheader("Or type your question")
        # Pre-fill with voice transcript when we have one
        query_from_voice = st.session_state.pop("query_from_voice", None)
        auto_submit = st.session_state.pop("auto_submit_voice", False)
        if query_from_voice is not None:
            st.session_state["query_input"] = query_from_voice
        query_text = st.text_input(
            "Enter your question",
            key="query_input",
        )

        model_choice = st.selectbox("Model", ["llama3", "mistral", "gemma"], index=0)
        submit = st.button("Submit") or auto_submit

        if submit and query_text:
            with st.spinner("Thinking..."):
                t0 = time.perf_counter()
                result = agent.ollama.generate_response(
                    agent.conversation.build_prompt(query_text),
                    model=model_choice,
                )
                resp = result.get("response", "")
                latency_ms = (time.perf_counter() - t0) * 1000
                llm_ms = result.get("latency_ms", 0)
                tokens = result.get("tokens", 0)
                agent.conversation.add_user(query_text)
                agent.conversation.add_assistant(resp)
                metrics.record_query(
                    query=query_text,
                    model=model_choice,
                    latency_ms=latency_ms,
                    llm_latency_ms=llm_ms,
                    tokens=tokens,
                )
            st.session_state.response = resp
            st.success(f"Response ({latency_ms:.0f} ms)")
            st.write(resp)
            wav = agent.tts.text_to_audio_bytes(resp)
            if wav:
                st.audio(wav, format="audio/wav")

        st.subheader("Live transcript")
        st.write(st.session_state.transcript or "_No transcript yet_")
        st.subheader("Model response")
        st.write(st.session_state.response or "_No response yet_")

    with col2:
        st.subheader("Monitoring")
        sys_metrics = get_system_metrics()
        st.metric("CPU %", f"{sys_metrics.get('cpu_percent', 0):.1f}")
        st.metric("Memory %", f"{sys_metrics.get('memory_percent', 0):.1f}")
        st.metric("Avg latency (ms)", f"{metrics.avg_latency_ms():.0f}")
        st.metric("Queries (window)", metrics.total_queries())
        st.metric("Total tokens", metrics.total_tokens())

        log_path = project_root / "logs" / "voice_queries.json"
        if log_path.exists():
            df = get_metrics_data(log_path)
            if not df.empty and "latency_ms" in df.columns:
                st.subheader("Latency distribution")
                st.bar_chart(df["latency_ms"].tail(50))

    if st.button("Clear conversation"):
        agent.clear_memory()
        st.session_state.transcript = ""
        st.session_state.response = ""
        st.rerun()


if __name__ == "__main__":
    main()
