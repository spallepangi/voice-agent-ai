#!/usr/bin/env python3
"""
Run the VoiceAgentAI voice agent (CLI).
Usage: from voice-agent-ai directory:
  PYTHONPATH=. python scripts/run_agent.py
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.agent.voice_agent import VoiceAgent
from src.observability.query_logger import QueryLogger
from src.monitoring.metrics_collector import MetricsCollector
from src.monitoring.prometheus_exporter import record_query


def main():
    logger = QueryLogger()
    metrics = MetricsCollector()

    def on_response(text: str):
        print("[Assistant]", text[:200] + ("..." if len(text) > 200 else ""))

    agent = VoiceAgent(
        ollama_model="llama3",
        on_transcript=lambda t: print("[You]", t),
        on_response=on_response,
    )
    print("VoiceAgentAI — Type your query and press Enter. Empty to exit.")
    while True:
        try:
            q = input("> ").strip()
            if not q:
                break
            result = agent.ollama.generate_response(
                agent.conversation.build_prompt(q),
            )
            resp = result["response"]
            latency_ms = result["latency_ms"]
            tokens = result["tokens"]
            agent.conversation.add_user(q)
            agent.conversation.add_assistant(resp)
            metrics.record_query(q, "llama3", latency_ms, 0, latency_ms, tokens)
            record_query(latency_ms, tokens)
            logger.log(q, "llama3", latency_ms, tokens, resp[:200])
            print(resp)
        except KeyboardInterrupt:
            break
    print("Goodbye.")


if __name__ == "__main__":
    main()
