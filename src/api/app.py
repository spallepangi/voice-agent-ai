"""
FastAPI backend for VoiceAgentAI.
Endpoints: /voice_query, /metrics, /system_health.
WebSockets for streaming responses.
"""
import time
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from src.monitoring.prometheus_exporter import (
    get_content_type,
    get_metrics_output,
    record_query,
)
from src.monitoring.system_metrics import get_system_metrics
from src.agent.voice_agent import VoiceAgent
from src.observability.query_logger import QueryLogger
from src.monitoring.metrics_collector import MetricsCollector

# Global agent and metrics (lazy init or lifespan)
_agent: Optional[VoiceAgent] = None
_metrics: Optional[MetricsCollector] = None
_query_log: Optional[QueryLogger] = None


def get_agent() -> VoiceAgent:
    global _agent
    if _agent is None:
        _agent = VoiceAgent(ollama_model="llama3")
    return _agent


def get_metrics() -> MetricsCollector:
    global _metrics
    if _metrics is None:
        _metrics = MetricsCollector()
    return _metrics


def get_query_log() -> QueryLogger:
    global _query_log
    if _query_log is None:
        _query_log = QueryLogger()
    return _query_log


class VoiceQueryRequest(BaseModel):
    query: str
    model: Optional[str] = "llama3"


async def lifespan(app: FastAPI):
    get_agent()
    get_metrics()
    get_query_log()
    yield


app = FastAPI(title="VoiceAgentAI", description="Production voice AI agent API", lifespan=lifespan)


@app.post("/voice_query")
async def voice_query(req: VoiceQueryRequest):
    """Process a text query (as if from voice) and return LLM response."""
    agent = get_agent()
    metrics = get_metrics()
    log = get_query_log()
    t0 = time.perf_counter()
    try:
        prompt = agent.conversation.build_prompt(req.query)
        result = agent.ollama.generate_response(
            prompt,
            model=req.model,
        )
        response = result.get("response", "")
        latency_ms = (time.perf_counter() - t0) * 1000
        llm_latency_ms = result.get("latency_ms", 0)
        tokens = result.get("tokens", 0)
        agent.conversation.add_user(req.query)
        agent.conversation.add_assistant(response)
        metrics.record_query(
            query=req.query,
            model=req.model or "llama3",
            latency_ms=latency_ms,
            llm_latency_ms=llm_latency_ms,
            tokens=tokens,
        )
        record_query(latency_ms, tokens)
        log.log(
            query=req.query,
            model=req.model or "llama3",
            latency_ms=latency_ms,
            tokens=tokens,
            response_preview=response[:200],
        )
        return {
            "response": response,
            "latency_ms": round(latency_ms, 2),
            "tokens": tokens,
        }
    except Exception as e:
        return {"error": str(e), "response": ""}


@app.get("/metrics")
async def metrics():
    """Prometheus /metrics endpoint."""
    return Response(
        content=get_metrics_output(),
        media_type=get_content_type(),
    )


@app.get("/system_health")
async def system_health():
    """System health: Ollama, CPU, memory."""
    agent = get_agent()
    ok = agent.ollama.health()
    sys_metrics = get_system_metrics()
    return {
        "ollama_available": ok,
        "system": sys_metrics,
    }


@app.websocket("/ws/voice")
async def websocket_voice(websocket: WebSocket):
    """WebSocket: receive text query, stream back response tokens."""
    await websocket.accept()
    agent = get_agent()
    try:
        while True:
            data = await websocket.receive_text()
            if not data.strip():
                continue
            for token in agent.streaming_llm.stream_tokens(
                agent.conversation.build_prompt(data),
            ):
                if token:
                    await websocket.send_text(token)
            await websocket.send_text("[DONE]")
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
