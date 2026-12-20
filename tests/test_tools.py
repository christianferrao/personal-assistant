from __future__ import annotations

from typing import Any

import pytest

from broco.tools import Tool, ToolRegistry


def handler(**kwargs: Any) -> Any:
    return kwargs


def test_register_and_lookup() -> None:
    registry = ToolRegistry()
    tool = Tool(name="echo", description="Echo input", handler=handler)
    registry.register(tool)

    assert registry.get("echo") == tool
    assert registry.get("missing") is None
    assert registry.names() == ["echo"]


def test_duplicate_registration_rejected() -> None:
    registry = ToolRegistry()
    tool = Tool(name="echo", description="Echo input", handler=handler)
    registry.register(tool)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)
