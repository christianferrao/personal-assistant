from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from broco.agent import (
    LIVE_DATA_GUARD_MESSAGE,
    SYSTEM_PROMPT,
    TOOL_UNAVAILABLE_MESSAGE,
    Agent,
)
from broco.config import Config, TierConfig
from broco.llm import ChatMetrics, ChatResult, Message, ModelLoadError
from broco.mood import Mood, StaticMoodProvider, build_system_prompt
from broco.storage import ConversationNotFoundError, Storage
from broco.tools import Tool, ToolRegistry
from broco.tools.clock import make_current_time_tool

TEST_MOOD = Mood("focused", "I feel focused and ready to help right now.")


class SequenceMoodProvider:
    """Returns pre-set moods in order and counts samples."""

    def __init__(self, moods: list[Mood]) -> None:
        self._moods = moods
        self.samples = 0

    def sample(self) -> Mood:
        mood = self._moods[min(self.samples, len(self._moods) - 1)]
        self.samples += 1
        return mood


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
        self.calls.append(
            {"messages": list(messages), "tier": tier, "tools": tools}
        )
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
    tool_calls: list[dict[str, Any]] | None = None,
) -> ChatResult:
    return ChatResult(
        content=content,
        model=model,
        thinking="thought",
        tool_calls=tool_calls or [],
        metrics=metrics or ChatMetrics(),
    )


def tool_call(name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    return {"function": {"name": name, "arguments": arguments}}


def make_test_registry(
    *,
    weather_handler: Callable[..., Any] | None = None,
) -> ToolRegistry:
    def default_weather(location: str) -> dict[str, Any]:
        return {"location": location, "temperature_c": 20}

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="weather",
            description="Get current weather",
            parameters={
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
                "additionalProperties": False,
            },
            handler=weather_handler or default_weather,
        )
    )
    registry.register(make_current_time_tool())
    registry.register(
        Tool(
            name="web_search",
            description="Search the web",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=lambda query: {"query": query, "results": []},
        )
    )
    return registry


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
        agent = Agent(
            client,
            storage,
            config,
            mood_provider=StaticMoodProvider(TEST_MOOD),
        )
        chunks: list[str] = []
        reply = agent.ask("How does TCP congestion control work?", on_text=chunks.append)
        conversation = storage.get_conversation(reply.conversation_id)
        messages = storage.get_messages(reply.conversation_id)
        decisions = storage.get_routing_decisions(reply.message_id)
        conversation_tier = storage.get_conversation_tier(reply.conversation_id)

    assert reply.content == "hello"
    assert reply.mood == TEST_MOOD.name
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
        {"role": "system", "content": build_system_prompt(SYSTEM_PROMPT, TEST_MOOD)},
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
        agent = Agent(
            client,
            storage,
            config,
            mood_provider=StaticMoodProvider(TEST_MOOD),
        )
        first = agent.ask("one")
        second = agent.ask("two", conversation_id=first.conversation_id)
        messages = storage.get_messages(first.conversation_id)

    assert second.conversation_id == first.conversation_id
    assert second.decision.tier == "main"
    assert second.decision.rule == "rule:session_affinity"
    assert client.calls[1]["messages"] == [
        {"role": "system", "content": build_system_prompt(SYSTEM_PROMPT, TEST_MOOD)},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "two"},
    ]
    assert [message.content for message in messages] == ["one", "first", "two", "second"]


def test_mood_is_sampled_per_message(tmp_path: Path) -> None:
    relaxed = Mood("relaxed", "I feel calm and relaxed right now.")
    tired = Mood("tired", "I feel tired and worn out right now.")
    client = FakeClient([make_result("first"), make_result("second")])
    provider = SequenceMoodProvider([relaxed, tired])
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(
            client,
            storage,
            Config(),
            mood_provider=provider,
        )
        first = agent.ask("one")
        second = agent.ask("two", conversation_id=first.conversation_id)

    assert provider.samples == 2
    assert first.mood == "relaxed"
    assert second.mood == "tired"
    assert client.calls[0]["messages"][0] == {
        "role": "system",
        "content": build_system_prompt(SYSTEM_PROMPT, relaxed),
    }
    assert client.calls[1]["messages"][0] == {
        "role": "system",
        "content": build_system_prompt(SYSTEM_PROMPT, tired),
    }


def test_mood_disabled_uses_base_system_prompt(tmp_path: Path) -> None:
    client = FakeClient([make_result("hi")])
    provider = SequenceMoodProvider([TEST_MOOD])
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(
            client,
            storage,
            Config(mood_enabled=False),
            mood_provider=provider,
        )
        reply = agent.ask("hello")

    assert provider.samples == 0
    assert reply.mood is None
    assert client.calls[0]["messages"][0] == {
        "role": "system",
        "content": SYSTEM_PROMPT,
    }


def test_tool_turn_samples_mood_once(tmp_path: Path) -> None:
    tired = Mood("tired", "I feel tired and worn out right now.")
    client = FakeClient(
        [
            make_result(
                "",
                tool_calls=[tool_call("weather", {"location": "Paris"})],
            ),
            make_result("It is 20C in Paris."),
        ]
    )
    provider = SequenceMoodProvider([TEST_MOOD, tired])
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(
            client,
            storage,
            Config(),
            tools=make_test_registry(),
            mood_provider=provider,
        )
        reply = agent.ask("What is the weather in Paris?")

    assert provider.samples == 1
    assert reply.mood == TEST_MOOD.name
    expected_system = {
        "role": "system",
        "content": build_system_prompt(SYSTEM_PROMPT, TEST_MOOD),
    }
    assert client.calls[0]["messages"][0] == expected_system
    assert client.calls[1]["messages"][0] == expected_system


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


def test_tool_loop_executes_tool_and_persists(tmp_path: Path) -> None:
    first_metrics = ChatMetrics(
        total_duration_ms=100,
        load_duration_ms=10,
        prompt_tokens=10,
        eval_tokens=5,
    )
    second_metrics = ChatMetrics(
        total_duration_ms=200,
        load_duration_ms=0,
        prompt_tokens=20,
        eval_tokens=8,
    )
    client = FakeClient(
        [
            make_result(
                "",
                metrics=first_metrics,
                tool_calls=[tool_call("weather", {"location": "Paris"})],
            ),
            make_result("It is 20C in Paris.", metrics=second_metrics),
        ]
    )
    config = Config()
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, config, tools=make_test_registry())
        chunks: list[str] = []
        reply = agent.ask("What is the weather in Paris?", on_text=chunks.append)
        stored_calls = storage.get_tool_calls(reply.message_id)
        decisions = storage.get_routing_decisions(reply.message_id)

    assert reply.content == "It is 20C in Paris."
    assert chunks == ["It is 20C in Paris."]
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].tool_name == "weather"
    assert reply.tool_calls[0].outcome.result == {
        "location": "Paris",
        "temperature_c": 20,
    }
    assert len(client.calls) == 2
    schemas = client.calls[0]["tools"]
    assert schemas is not None
    assert [schema["function"]["name"] for schema in schemas] == [
        "current_time",
        "weather",
        "web_search",
    ]
    second_messages = client.calls[1]["messages"]
    assert second_messages[-2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [tool_call("weather", {"location": "Paris"})],
    }
    assert second_messages[-1] == {
        "role": "tool",
        "tool_name": "weather",
        "content": json.dumps({"location": "Paris", "temperature_c": 20}),
    }
    assert len(stored_calls) == 1
    assert stored_calls[0].status == "ok"
    assert stored_calls[0].arguments == {"location": "Paris"}
    assert stored_calls[0].result == {"location": "Paris", "temperature_c": 20}
    assert stored_calls[0].started_at
    assert stored_calls[0].finished_at
    assert decisions[0].duration_ms == 300
    assert decisions[0].load_ms == 10
    assert decisions[0].prompt_tokens == 30
    assert decisions[0].eval_tokens == 13


def test_tool_loop_accepts_json_string_arguments(tmp_path: Path) -> None:
    client = FakeClient(
        [
            make_result(
                "",
                tool_calls=[tool_call("weather", '{"location": "Paris"}')],
            ),
            make_result("It is 20C in Paris."),
        ]
    )
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        reply = agent.ask("What is the weather in Paris?")

    assert reply.content == "It is 20C in Paris."
    assert reply.tool_calls[0].outcome.status == "ok"


def test_tool_loop_returns_handler_error_to_model(tmp_path: Path) -> None:
    def failing_weather(location: str) -> dict[str, Any]:
        raise RuntimeError("upstream down")

    client = FakeClient(
        [
            make_result(
                "",
                tool_calls=[tool_call("weather", {"location": "Paris"})],
            ),
            make_result("Sorry, the weather lookup failed."),
        ]
    )
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(
            client,
            storage,
            Config(),
            tools=make_test_registry(weather_handler=failing_weather),
        )
        reply = agent.ask("What is the weather in Paris?", on_text=lambda text: None)
        stored_calls = storage.get_tool_calls(reply.message_id)

    assert reply.content == "Sorry, the weather lookup failed."
    assert reply.tool_calls[0].outcome.status == "error"
    assert reply.tool_calls[0].outcome.error == "RuntimeError: upstream down"
    tool_message = client.calls[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert "upstream down" in tool_message["content"]
    assert stored_calls[0].status == "error"
    assert stored_calls[0].error == "RuntimeError: upstream down"


def test_tool_loop_returns_validation_error_to_model(tmp_path: Path) -> None:
    client = FakeClient(
        [
            make_result("", tool_calls=[tool_call("weather", {})]),
            make_result("I need a city to check the weather."),
        ]
    )
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        reply = agent.ask("What is the weather in Paris?")
        stored_calls = storage.get_tool_calls(reply.message_id)

    assert reply.content == "I need a city to check the weather."
    assert reply.tool_calls[0].outcome.status == "error"
    assert reply.tool_calls[0].outcome.error is not None
    assert "invalid arguments" in reply.tool_calls[0].outcome.error
    assert stored_calls[0].status == "error"


def test_tool_loop_returns_unknown_tool_error(tmp_path: Path) -> None:
    client = FakeClient(
        [
            make_result("", tool_calls=[tool_call("missing_tool", {})]),
            make_result("I could not use that tool."),
        ]
    )
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        reply = agent.ask("What can you do?")
        stored_calls = storage.get_tool_calls(reply.message_id)

    assert reply.tool_calls[0].outcome.error == "unknown tool: missing_tool"
    assert stored_calls[0].tool_name == "missing_tool"
    assert stored_calls[0].status == "error"


def test_live_data_guard_retries_then_uses_tool(tmp_path: Path) -> None:
    client = FakeClient(
        [
            make_result("It is 3 PM."),
            make_result(
                "",
                tool_calls=[tool_call("current_time", {})],
            ),
            make_result("The current time is 15:00."),
        ]
    )
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        chunks: list[str] = []
        reply = agent.ask("What time is it?", on_text=chunks.append)
        stored_calls = storage.get_tool_calls(reply.message_id)

    assert reply.content == "The current time is 15:00."
    assert chunks == ["The current time is 15:00."]
    assert len(client.calls) == 3
    retry_messages = client.calls[1]["messages"]
    assert retry_messages[-2] == {"role": "assistant", "content": "It is 3 PM."}
    assert retry_messages[-1]["role"] == "user"
    assert "do not invent" in retry_messages[-1]["content"]
    assert stored_calls[0].tool_name == "current_time"
    assert stored_calls[0].status == "ok"


def test_live_data_guard_falls_back_without_tool(tmp_path: Path) -> None:
    client = FakeClient(
        [
            make_result("It is 3 PM."),
            make_result("Still 3 PM."),
        ]
    )
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        chunks: list[str] = []
        reply = agent.ask("What time is it?", on_text=chunks.append)
        stored_calls = storage.get_tool_calls(reply.message_id)

    assert reply.content == LIVE_DATA_GUARD_MESSAGE
    assert chunks == [LIVE_DATA_GUARD_MESSAGE]
    assert "3 PM" not in reply.content
    assert len(client.calls) == 2
    assert stored_calls == []


def test_live_data_guard_when_tools_not_available(tmp_path: Path) -> None:
    client = FakeClient([])
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        chunks: list[str] = []
        reply = agent.ask(
            "What time is it?",
            tier_override="fast",
            on_text=chunks.append,
        )

    expected = TOOL_UNAVAILABLE_MESSAGE.format(tier="fast")
    assert reply.content == expected
    assert chunks == [expected]
    assert client.calls == []
    assert reply.decision.tier == "fast"


def test_tool_loop_stops_after_max_rounds(tmp_path: Path) -> None:
    results: list[ChatResult | Exception] = [
        make_result("", tool_calls=[tool_call("weather", {"location": "Paris"})])
        for _ in range(5)
    ]
    results.append(make_result("Done after tools."))
    client = FakeClient(results)
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        chunks: list[str] = []
        reply = agent.ask("What is the weather in Paris?", on_text=chunks.append)
        stored_calls = storage.get_tool_calls(reply.message_id)

    assert reply.content == "Done after tools."
    assert chunks == ["Done after tools."]
    assert len(client.calls) == 6
    assert client.calls[-1]["tools"] is None
    assert len(reply.tool_calls) == 5
    assert len(stored_calls) == 5


def test_tools_not_offered_to_advanced_tier(tmp_path: Path) -> None:
    client = FakeClient([make_result("answer")])
    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(client, storage, Config(), tools=make_test_registry())
        agent.ask("Design a distributed cache")

    assert client.calls[0]["tools"] is None
