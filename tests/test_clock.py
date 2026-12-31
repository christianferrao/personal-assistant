from __future__ import annotations

from datetime import datetime
from typing import Any

from broco.tools import ToolRegistry
from broco.tools.clock import make_current_time_tool


def test_current_time_tool() -> None:
    registry = ToolRegistry()
    registry.register(make_current_time_tool())

    outcome = registry.run("current_time", {})

    assert outcome.status == "ok"
    assert isinstance(outcome.result, dict)
    result: dict[str, Any] = outcome.result
    for key in ("date", "time", "weekday", "timezone", "local_iso", "utc_iso"):
        assert key in result
    datetime.fromisoformat(str(result["local_iso"]))
    datetime.fromisoformat(str(result["utc_iso"]))


def test_current_time_rejects_extra_arguments() -> None:
    registry = ToolRegistry()
    registry.register(make_current_time_tool())

    outcome = registry.run("current_time", {"unexpected": "value"})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "invalid arguments" in outcome.error
