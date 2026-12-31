"""Current date and time tool."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from broco.tools.registry import Tool


def current_time() -> dict[str, Any]:
    local_now = datetime.now().astimezone()
    utc_now = datetime.now(UTC)
    return {
        "date": local_now.date().isoformat(),
        "time": local_now.time().isoformat(timespec="seconds"),
        "weekday": local_now.strftime("%A"),
        "timezone": local_now.tzname(),
        "local_iso": local_now.isoformat(timespec="seconds"),
        "utc_iso": utc_now.isoformat(timespec="seconds"),
    }


def make_current_time_tool() -> Tool:
    return Tool(
        name="current_time",
        description="Get the current local date and time, weekday, and timezone.",
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler=current_time,
    )
