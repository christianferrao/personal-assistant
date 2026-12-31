from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from broco.config import Config, TierConfig
from broco.router import Router, expected_tools, parse_prompt_command

PROMPT_DATA = Path(__file__).parent / "data" / "routing_prompts.json"
ROUTING_PROMPTS: list[dict[str, Any]] = json.loads(PROMPT_DATA.read_text(encoding="utf-8"))
FAST_ENABLED_CONFIG = Config(
    fast=TierConfig(model="qwen3:4b", num_ctx=4096, think=False, enabled=True)
)


@pytest.mark.parametrize(
    "case",
    ROUTING_PROMPTS,
    ids=[str(case["prompt"][:35]) for case in ROUTING_PROMPTS],
)
def test_routing_prompt_set(case: dict[str, Any]) -> None:
    config = FAST_ENABLED_CONFIG
    decision = Router(config).route(str(case["prompt"]))

    assert decision.tier == case["expected_tier"]
    assert decision.tool_intent is bool(case.get("tool_intent", False))
    assert decision.model == config.tier(case["expected_tier"]).model
    assert decision.rule
    assert decision.reason
    assert decision.is_override is False


def test_default_config_routes_fast_signals_to_main_when_fast_disabled() -> None:
    decision = Router(Config()).route("hi")
    assert decision.tier == "main"
    assert decision.rule == "rule:fallback_disabled"


def test_session_affinity_fast() -> None:
    decision = Router(FAST_ENABLED_CONFIG).route(
        "Can you tell me about the Roman Empire?",
        conversation_tier="fast",
    )
    assert decision.tier == "fast"
    assert decision.rule == "rule:session_affinity"


def test_session_affinity_advanced() -> None:
    decision = Router(Config()).route("hi", conversation_tier="advanced")
    assert decision.tier == "advanced"
    assert decision.rule == "rule:session_affinity"


def test_session_affinity_main() -> None:
    decision = Router(Config()).route("hi", conversation_tier="main")
    assert decision.tier == "main"
    assert decision.rule == "rule:session_affinity"


def test_fast_conversation_escalates_on_complex_request() -> None:
    decision = Router(FAST_ENABLED_CONFIG).route(
        "Design a REST API for task management",
        conversation_tier="fast",
    )
    assert decision.tier == "advanced"
    assert decision.rule == "rule:advanced_signal"


def test_advanced_conversation_uses_main_for_tools() -> None:
    decision = Router(Config()).route(
        "What is the weather in Paris?",
        conversation_tier="advanced",
    )
    assert decision.tier == "main"
    assert decision.rule == "rule:tool_intent"
    assert decision.tool_intent is True


def test_fast_conversation_uses_main_for_tasks() -> None:
    decision = Router(FAST_ENABLED_CONFIG).route(
        "Give me a recipe for soup",
        conversation_tier="fast",
    )
    assert decision.tier == "main"
    assert decision.rule == "rule:main_signal"


def test_tier_override_wins() -> None:
    decision = Router(Config()).route(
        "Design a distributed system",
        tier_override="fast",
    )
    assert decision.tier == "fast"
    assert decision.model == "qwen3:4b"
    assert decision.is_override is True
    assert decision.rule == "override:tier"


def test_tier_override_works_even_when_tier_disabled() -> None:
    assert Config().fast.enabled is False
    decision = Router(Config()).route("hi", tier_override="fast")
    assert decision.tier == "fast"
    assert decision.is_override is True


def test_deep_override_on_greeting() -> None:
    decision = Router(Config()).route("hi", tier_override="advanced")
    assert decision.tier == "advanced"
    assert decision.model == "huihui_ai/qwen3-abliterated:14b"
    assert decision.is_override is True


def test_model_override() -> None:
    decision = Router(Config()).route("hi", model_override="custom:1b")
    assert decision.tier == "main"
    assert decision.model == "custom:1b"
    assert decision.is_override is True
    assert decision.rule == "override:model"


def test_disabled_fast_falls_back_to_main() -> None:
    config = Config(fast=TierConfig(model="qwen3:4b", num_ctx=4096, enabled=False))
    decision = Router(config).route("hi")
    assert decision.tier == "main"
    assert decision.rule == "rule:fallback_disabled"


def test_disabled_advanced_falls_back_to_main() -> None:
    config = Config(
        advanced=TierConfig(
            model="huihui_ai/qwen3-abliterated:14b",
            num_ctx=8192,
            enabled=False,
        )
    )
    decision = Router(config).route("Design a distributed cache")
    assert decision.tier == "main"
    assert decision.rule == "rule:fallback_disabled"


def test_parse_prompt_command() -> None:
    assert parse_prompt_command("/fast hello") == ("fast", "hello")
    assert parse_prompt_command("/deep design a cache") == ("advanced", "design a cache")
    assert parse_prompt_command("/FAST\nhello") == ("fast", "hello")
    assert parse_prompt_command("/fast") == ("fast", "")
    assert parse_prompt_command("hello /fast") == (None, "hello /fast")
    assert parse_prompt_command("  hi  ") == (None, "hi")


def test_expected_tools() -> None:
    assert expected_tools("What is the weather in Paris?") == {"weather"}
    assert expected_tools("What time is it?") == {"current_time"}
    assert expected_tools("search the web for python") == {"web_search"}
    assert expected_tools("latest news about python") == {"web_search"}
    assert expected_tools("weather and current time") == {"weather", "current_time"}
    assert expected_tools("hello there") == set()
