"""
WebSocket server utilities for VoiceAgentAI.
Streaming voice/response over WebSocket.
"""
import asyncio
import json
from typing import Any, AsyncGenerator, Optional

from src.agent.voice_agent import VoiceAgent
from src.llm.streaming_llm import StreamingLLM


async def stream_response_over_ws(
    agent: VoiceAgent,
    query: str,
    send_fn,
) -> str:
    """
    Stream LLM response and send each token via send_fn (e.g. websocket.send_text).
    Returns full response text.
    """
    prompt = agent.conversation.build_prompt(query)
    full = []
    for token in agent.streaming_llm.stream_tokens(prompt):
        if token:
            full.append(token)
            await send_fn(json.dumps({"type": "token", "content": token}))
    response = "".join(full)
    agent.conversation.add_user(query)
    agent.conversation.add_assistant(response)
    await send_fn(json.dumps({"type": "done", "content": response}))
    return response
