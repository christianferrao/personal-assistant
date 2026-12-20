from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from broco.agent import SYSTEM_PROMPT, Agent
from broco.config import Config, TierConfig
from broco.llm import ChatMetrics, ChatResult, Message, ModelLoadError
from broco.storage import ConversationNotFoundError, Storage


class FakeClient:
    def __init__(self, results: list[ChatResult | Exception] | None = None) -> None:
        self.results = results or []
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[Message],
        *,
        tier: TierConfig,
        tools: Any = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ChatResult:
        self.calls.append({"messages": messages, "tier": tier, "tools": tools})
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        if on_text is not None and result.content:
            on_text(result.content)
        return result


def fast_enabled_config() -> Config:
    return Config(fast=TierConfig(model="qwen3:4b", num_ctx=4096, think=False, enabled=True))


def make_result(
    content: str = "hello",
    model: str = "qwen3:8b",
    *,
    metrics: ChatMetrics | None = None,
) -> ChatResult:
    return ChatResult(
        content=content,
        model=model,
        thinking="thought",
        metrics=metrics or ChatMetrics(),
    )


def test_ask_persists_new_conversation_and_routing(tmp_path: Path) -> None:
    metrics = ChatMetrics(
        total_duration_ms=1200,
        load_duration_ms=300,
        prompt_tokens=20,
        eval_tokens=5,
    )
    client = FakeClient([make_result(metrics=metrics)])
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        chunks: list[str] = []
        reply = agent.ask("How does TCP congestion control work?", on_text=chunks.append)
        conversation = storage.get_conversation(reply.conversation_id)
        messages = storage.get_messages(reply.conversation_id)
        decisions = storage.get_routing_decisions(reply.message_id)
        conversation_tier = storage.get_conversation_tier(reply.conversation_id)

    assert reply.content == "hello"
    assert chunks == ["hello"]
    assert reply.decision.tier == "main"
    assert reply.decision.rule == "rule:default"
    assert conversation is not None
    assert conversation.title == "How does TCP congestion control work?"
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "How does TCP congestion control work?"
    assert messages[1].content == "hello"
    assert messages[1].model == "qwen3:8b"
    assert messages[1].thinking == "thought"
    assert client.calls[0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "How does TCP congestion control work?"},
    ]
    assert client.calls[0]["tier"] == config.main
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.tier == "main"
    assert decision.model == "qwen3:8b"
    assert decision.rule == "rule:default"
    assert decision.reason
    assert decision.is_override is False
    assert decision.duration_ms == 1200
    assert decision.load_ms == 300
    assert decision.prompt_tokens == 20
    assert decision.eval_tokens == 5
    assert conversation_tier == "main"


def test_ask_routes_greeting_to_fast_tier(tmp_path: Path) -> None:
    client = FakeClient([make_result("hi!", "qwen3:4b")])
    config = fast_enabled_config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        reply = agent.ask("hello")
        conversation_tier = storage.get_conversation_tier(reply.conversation_id)

    assert reply.decision.tier == "fast"
    assert reply.decision.rule == "rule:fast_signal"
    assert client.calls[0]["tier"] == config.fast
    assert conversation_tier == "fast"


def test_default_config_routes_greeting_to_main(tmp_path: Path) -> None:
    client = FakeClient([make_result("hi!", "qwen3:8b")])
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config())
        reply = agent.ask("hello")

    assert reply.decision.tier == "main"
    assert reply.decision.rule == "rule:fallback_disabled"


def test_ask_resumes_conversation_with_history_and_affinity(tmp_path: Path) -> None:
    client = FakeClient([make_result("first"), make_result("second")])
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        first = agent.ask("one")
        second = agent.ask("two", conversation_id=first.conversation_id)
        messages = storage.get_messages(first.conversation_id)

    assert second.conversation_id == first.conversation_id
    assert second.decision.tier == "main"
    assert second.decision.rule == "rule:session_affinity"
    assert client.calls[1]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "two"},
    ]
    assert [message.content for message in messages] == ["one", "first", "two", "second"]


def test_fast_conversation_stays_fast_on_simple_follow_up(tmp_path: Path) -> None:
    client = FakeClient([make_result("hi", "qwen3:4b"), make_result("story", "qwen3:4b")])
    config = fast_enabled_config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        first = agent.ask("hello")
        second = agent.ask(
            "Tell me a long story about friendly dragons",
            conversation_id=first.conversation_id,
        )

    assert first.decision.tier == "fast"
    assert second.decision.tier == "fast"
    assert second.decision.rule == "rule:session_affinity"


def test_prompt_command_overrides_tier(tmp_path: Path) -> None:
    client = FakeClient([make_result("ok", "huihui_ai/qwen3-abliterated:14b")])
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        reply = agent.ask("/deep design a cache")

    assert reply.decision.tier == "advanced"
    assert reply.decision.is_override is True
    assert reply.decision.rule == "override:tier"
    assert client.calls[0]["tier"].model == "huihui_ai/qwen3-abliterated:14b"
    assert client.calls[0]["messages"][-1] == {"role": "user", "content": "design a cache"}


def test_model_override(tmp_path: Path) -> None:
    client = FakeClient([make_result("ok", "custom:1b")])
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        reply = agent.ask("hello", model_override="custom:1b")

    assert reply.decision.tier == "main"
    assert reply.decision.model == "custom:1b"
    assert reply.decision.rule == "override:model"
    assert client.calls[0]["tier"].model == "custom:1b"


def test_ask_unknown_conversation(tmp_path: Path) -> None:
    client = FakeClient()
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        with pytest.raises(ConversationNotFoundError):
            agent.ask("hi", conversation_id=42)
    assert client.calls == []


def test_ask_empty_prompt(tmp_path: Path) -> None:
    client = FakeClient()
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        with pytest.raises(ValueError, match="prompt"):
            agent.ask("   ")
        with pytest.raises(ValueError, match="prompt"):
            agent.ask("/fast")
    assert client.calls == []


def test_failed_request_persists_nothing(tmp_path: Path) -> None:
    client = FakeClient([ModelLoadError("model requires more system memory")])
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        with pytest.raises(ModelLoadError, match="memory"):
            agent.ask("Design a system")
        assert storage.list_conversations() == []


def test_failed_follow_up_keeps_conversation_unchanged(tmp_path: Path) -> None:
    client = FakeClient(
        [make_result("first"), ModelLoadError("model requires more system memory")]
    )
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config)
        first = agent.ask("one")
        before_messages = storage.get_messages(first.conversation_id)
        with pytest.raises(ModelLoadError):
            agent.ask("Design a system", conversation_id=first.conversation_id)
        after_messages = storage.get_messages(first.conversation_id)
        decisions = storage.get_routing_decisions(first.message_id)

    assert [message.content for message in before_messages] == ["one", "first"]
    assert [message.content for message in after_messages] == ["one", "first"]
    assert len(decisions) == 1
