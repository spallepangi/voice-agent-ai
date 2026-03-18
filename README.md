# VoiceAgentAI

Production-ready real-time voice AI agent platform. Runs **fully locally** with open-source tools—no API keys required.

## Overview

VoiceAgentAI captures microphone input, transcribes with **Whisper**, reasons with a local **Ollama** LLM (llama3, mistral, gemma), and speaks responses with **Piper TTS**. The stack includes streaming (WebSockets), monitoring (**Prometheus**), and observability (**Grafana**-ready metrics and query logs).

### Features

- **Streaming microphone** → chunked audio to the pipeline  
- **Speech-to-text** → Whisper (local)  
- **LLM reasoning** → Ollama (local): llama3, mistral, gemma  
- **Text-to-speech** → Piper (local)  
- **Real-time token streaming** → lower perceived latency  
- **Monitoring & observability** → Prometheus metrics, latency tracking, system (CPU/RAM/GPU)  
- **Metrics logging & dashboards** → query log, charts (latency, QPM, tokens, CPU, memory)

---

## Architecture

```
                    ┌─────────────────┐
                    │   Microphone    │
                    └────────┬────────┘
                             │ audio chunks
                             ▼
                    ┌─────────────────┐
                    │     Whisper     │  STT
                    └────────┬────────┘
                             │ text
                             ▼
                    ┌─────────────────┐
                    │      Ollama     │  LLM (streaming)
                    └────────┬────────┘
                             │ tokens / text
                             ▼
                    ┌─────────────────┐
                    │  Piper TTS      │
                    └────────┬────────┘
                             │ audio
                             ▼
                    ┌─────────────────┐
                    │  Audio playback │
                    └─────────────────┘

     Observability: Prometheus ← metrics_collector, system_metrics
                    Grafana ← /metrics
                    logs/voice_queries.json ← query_logger
```

---

## Tech Stack

| Component        | Technology        |
|-----------------|-------------------|
| Backend         | Python, FastAPI   |
| UI              | Streamlit         |
| Speech-to-text  | Whisper           |
| LLM             | Ollama (local)    |
| Text-to-speech  | Piper             |
| Metrics         | Prometheus        |
| Dashboards      | Grafana, matplotlib |
| Streaming       | WebSockets        |
| System metrics  | psutil            |
| Analytics       | pandas, matplotlib |

---

## Installation

### 1. Clone and virtual environment

```bash
cd voice-agent-ai
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ollama (LLM)

Install [Ollama](https://ollama.ai) and pull a model:

```bash
ollama pull llama3
# or: ollama pull mistral, ollama pull gemma
```

### 3. Whisper (STT)

Installed via `pip` (`openai-whisper`). First run will download the chosen model (e.g. `base`).

### 4. Piper (TTS)

- **Option A:** Install [Piper](https://github.com/rhasspy/piper) and download a voice model. Set `PIPER_MODEL_PATH` to the `.onnx` model file.
- **Option B:** If Piper is not installed, the agent still runs; TTS will return no audio and playback will be skipped.

### 5. (Optional) Prometheus & Grafana

- Install Prometheus and scrape the FastAPI `/metrics` endpoint.
- Use Grafana to build dashboards from the same metrics.

---

## How to Run

All commands are intended to be run from the **project root** (`voice-agent-ai/`). No automatic startup—run each part manually.

### FastAPI backend (with /metrics and /system_health)

```bash
cd voice-agent-ai
PYTHONPATH=. uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

- **POST /voice_query** — JSON body: `{"query": "What is hypertension?", "model": "llama3"}`  
- **GET /metrics** — Prometheus metrics  
- **GET /system_health** — Ollama + CPU/memory  
- **WebSocket /ws/voice** — stream text query, receive token stream  

### Streamlit UI

```bash
cd voice-agent-ai
PYTHONPATH=. streamlit run src/ui/streamlit_voice_app.py
```

Use the text input to send queries; view transcript, response, and monitoring metrics.

### CLI agent (no server)

```bash
cd voice-agent-ai
PYTHONPATH=. python scripts/run_agent.py
```

Type queries in the terminal; responses are printed and logged.

### Monitoring dashboard (generate charts)

```bash
cd voice-agent-ai
PYTHONPATH=. python scripts/run_monitoring.py
```

Writes charts under `metrics/` (latency histogram, QPM, tokens, system metrics).

---

## Example Voice Query

**User:** “What is hypertension?”

**Flow:** Microphone → Whisper (transcript) → Ollama (llama3) → Piper (audio) → playback.

**Logged (e.g. in `logs/voice_queries.json`):**

```json
{
  "timestamp": "2025-03-16T12:00:00.000000+00:00",
  "query": "What is hypertension?",
  "model": "llama3",
  "latency_ms": 2300,
  "tokens": 120
}
```

---

## Project Structure

```
voice-agent-ai/
├── src/
│   ├── audio/           # microphone_stream, audio_utils
│   ├── stt/             # whisper_transcriber
│   ├── llm/             # ollama_client, streaming_llm
│   ├── tts/             # piper_tts, audio_player
│   ├── agent/           # voice_agent, conversation_manager
│   ├── monitoring/      # metrics_collector, latency_tracker, system_metrics, prometheus_exporter
│   ├── observability/   # query_logger, trace_manager
│   ├── api/             # app (FastAPI), websocket_server
│   ├── dashboard/       # metrics_dashboard
│   └── ui/              # streamlit_voice_app
├── scripts/             # run_agent, run_monitoring
├── logs/                # voice_queries.json
├── metrics/             # metrics_store.json, generated charts
├── requirements.txt
└── README.md
```

---

## Prometheus Metrics

| Metric                    | Type      | Description                    |
|---------------------------|-----------|--------------------------------|
| `voice_query_latency_ms`  | Histogram | End-to-end query latency      |
| `voice_queries_total`     | Counter   | Total voice queries           |
| `tokens_generated_total`  | Counter   | Total LLM tokens              |
| `system_cpu_usage`        | Gauge     | CPU %                          |
| `system_memory_usage`     | Gauge     | Memory %                       |

---

## License

Use and modify as needed for your project.
