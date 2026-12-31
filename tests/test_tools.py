from __future__ import annotations

from typing import Any

import pytest

from broco.tools import Tool, ToolRegistry

OBJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"value": {"type": "string"}},
    "required": ["value"],
    "additionalProperties": False,
}


def echo_handler(value: str) -> dict[str, str]:
    return {"echo": value}


def make_tool(name: str = "echo") -> Tool:
    return Tool(
        name=name,
        description="Echo input",
        parameters=OBJECT_SCHEMA,
        handler=echo_handler,
    )


def test_register_and_lookup() -> None:
    registry = ToolRegistry()
    tool = make_tool()
    registry.register(tool)

    assert registry.get("echo") == tool
    assert registry.get("missing") is None
    assert registry.names() == ["echo"]


def test_duplicate_registration_rejected() -> None:
    registry = ToolRegistry()
    tool = make_tool()
    registry.register(tool)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)


def test_tool_definition_validation() -> None:
    with pytest.raises(ValueError, match="name"):
        Tool(name="", description="d", parameters=OBJECT_SCHEMA, handler=echo_handler)
    with pytest.raises(ValueError, match="description"):
        Tool(name="x", description="", parameters=OBJECT_SCHEMA, handler=echo_handler)
    with pytest.raises(ValueError, match="object schema"):
        Tool(name="x", description="d", parameters={"type": "string"}, handler=echo_handler)


def test_schemas_sorted_and_formatted() -> None:
    registry = ToolRegistry()
    registry.register(make_tool("zeta"))
    registry.register(make_tool("alpha"))

    assert registry.schemas() == [
        {
            "type": "function",
            "function": {
                "name": "alpha",
                "description": "Echo input",
                "parameters": OBJECT_SCHEMA,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "zeta",
                "description": "Echo input",
                "parameters": OBJECT_SCHEMA,
            },
        },
    ]


def test_run_success() -> None:
    registry = ToolRegistry()
    registry.register(make_tool())
    outcome = registry.run("echo", {"value": "hi"})

    assert outcome.status == "ok"
    assert outcome.error is None
    assert outcome.result == {"echo": "hi"}
    assert outcome.to_content() == '{"echo": "hi"}'


def test_run_unknown_tool() -> None:
    registry = ToolRegistry()
    outcome = registry.run("missing", {})

    assert outcome.status == "error"
    assert outcome.error == "unknown tool: missing"
    assert "unknown tool" in outcome.to_content()


def test_run_invalid_arguments() -> None:
    calls: list[dict[str, Any]] = []

    def handler(value: str) -> str:
        calls.append({"value": value})
        return value

    registry = ToolRegistry()
    registry.register(
        Tool(name="echo", description="d", parameters=OBJECT_SCHEMA, handler=handler)
    )

    missing = registry.run("echo", {})
    wrong_type = registry.run("echo", {"value": 3})
    extra = registry.run("echo", {"value": "ok", "extra": True})

    assert missing.status == "error"
    assert missing.error is not None and "invalid arguments" in missing.error
    assert wrong_type.status == "error"
    assert extra.status == "error"
    assert calls == []


def test_run_handler_exception() -> None:
    def failing(value: str) -> str:
        raise ValueError("boom")

    registry = ToolRegistry()
    registry.register(
        Tool(name="fail", description="d", parameters=OBJECT_SCHEMA, handler=failing)
    )
    outcome = registry.run("fail", {"value": "x"})

    assert outcome.status == "error"
    assert outcome.error == "ValueError: boom"


def test_run_non_json_result() -> None:
    def bad(value: str) -> Any:
        return {"value": value, "bad": object()}

    registry = ToolRegistry()
    registry.register(
        Tool(name="bad", description="d", parameters=OBJECT_SCHEMA, handler=bad)
    )
    outcome = registry.run("bad", {"value": "x"})

    assert outcome.status == "error"
    assert outcome.error is not None and "non-JSON" in outcome.error
