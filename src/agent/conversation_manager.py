"""
Conversation memory for VoiceAgentAI.
Maintains context for multi-turn voice interactions.
"""
from typing import List, Optional

from pydantic import BaseModel


class Turn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ConversationManager:
    """
    In-memory conversation history. Supports system prompt and turn limit.
    """

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        max_turns: int = 20,
    ):
        self.system_prompt = system_prompt or (
            "You are a helpful voice assistant. Answer concisely and clearly."
        )
        self.max_turns = max_turns
        self._turns: List[Turn] = []

    def add_user(self, content: str) -> "ConversationManager":
        self._turns.append(Turn(role="user", content=content))
        self._trim()
        return self

    def add_assistant(self, content: str) -> "ConversationManager":
        self._turns.append(Turn(role="assistant", content=content))
        self._trim()
        return self

    def _trim(self):
        if len(self._turns) > self.max_turns:
            self._turns = self._turns[-self.max_turns :]

    def clear(self) -> "ConversationManager":
        self._turns.clear()
        return self

    def build_prompt(self, new_user_message: str) -> str:
        """
        Build a single prompt string for the LLM including history.
        Format: system + user/assistant turns + new user message.
        """
        parts = [f"System: {self.system_prompt}\n\n"]
        for t in self._turns:
            prefix = "User:" if t.role == "user" else "Assistant:"
            parts.append(f"{prefix} {t.content}\n\n")
        parts.append(f"User: {new_user_message}\n\nAssistant:")
        return "".join(parts)

    def get_messages_for_api(self) -> List[dict]:
        """Return list of {role, content} for API-style chat."""
        out = [{"role": "system", "content": self.system_prompt}]
        for t in self._turns:
            out.append({"role": t.role, "content": t.content})
        return out

    @property
    def turns(self) -> List[Turn]:
        return list(self._turns)
