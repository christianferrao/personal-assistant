"""Tool registry and built-in tools."""

from __future__ import annotations

from broco.config import Config
from broco.tools.clock import make_current_time_tool
from broco.tools.registry import Tool, ToolOutcome, ToolRegistry
from broco.tools.search import make_web_search_tool
from broco.tools.weather import make_weather_tool


def build_default_registry(config: Config) -> ToolRegistry:
    """Register the built-in tools for Broco."""
    registry = ToolRegistry()
    registry.register(make_current_time_tool())
    registry.register(make_weather_tool(config))
    registry.register(make_web_search_tool(config))
    return registry


__all__ = [
    "Tool",
    "ToolOutcome",
    "ToolRegistry",
    "build_default_registry",
]
