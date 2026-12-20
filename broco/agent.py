"""Minimal conversation loop skeleton."""

from __future__ import annotations

from dataclasses import dataclass, field

from broco.llm import ChatClient, Message

SYSTEM_PROMPT = "You are Broco, a local-first personal AI assistant. Be concise and helpful."


@dataclass
class Agent:
    """Keeps conversation history and delegates to a chat client."""

    client: ChatClient
    system_prompt: str = SYSTEM_PROMPT
    history: list[Message] = field(default_factory=list)

    def ask(self, prompt: str) -> str:
        messages: list[Message] = [
            {"role": "system", "content": self.system_prompt},
            *self.history,
            {"role": "user", "content": prompt},
        ]
        reply = self.client.chat(messages)
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": reply})
        return reply
