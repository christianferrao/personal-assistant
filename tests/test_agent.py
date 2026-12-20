from __future__ import annotations

from broco.agent import SYSTEM_PROMPT, Agent
from broco.llm import Message


class FakeClient:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        return self.replies.pop(0)


def test_ask_sends_system_prompt_and_keeps_history() -> None:
    client = FakeClient(["hello", "second"])
    agent = Agent(client)

    assert agent.ask("hi") == "hello"
    assert agent.ask("again") == "second"

    assert client.calls[0] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "hi"},
    ]
    assert client.calls[1] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "again"},
    ]
    assert agent.history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "second"},
    ]
