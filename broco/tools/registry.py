"""Tool definitions, validation, execution, and Ollama schema export."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jsonschema


@dataclass(frozen=True)
class Tool:
    """Metadata, JSON Schema parameters, and handler for a registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tool name must not be empty")
        if not self.description:
            raise ValueError("tool description must not be empty")
        if not isinstance(self.parameters, dict) or self.parameters.get("type") != "object":
            raise ValueError("tool parameters must be a JSON object schema")


@dataclass(frozen=True)
class ToolOutcome:
    """Result of validating and running a tool call."""

    tool_name: str
    arguments: dict[str, Any]
    result: Any | None = None
    error: str | None = None

    @property
    def status(self) -> str:
        return "ok" if self.error is None else "error"

    def to_content(self) -> str:
        """Serialize the outcome as the content of a `tool` message."""
        if self.error is not None:
            return json.dumps({"error": self.error}, ensure_ascii=False)
        return json.dumps(self.result, ensure_ascii=False)


def _validation_detail(error: jsonschema.ValidationError) -> str:
    path = ".".join(str(part) for part in error.absolute_path)
    message = str(error.message)
    if path:
        return f"{path}: {message}"
    return message


class ToolRegistry:
    """In-memory registry of tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """Return Ollama tool definitions sorted by tool name."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in (self._tools[name] for name in self.names())
        ]

    def run(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        """Validate arguments, run a tool, and capture errors as an outcome."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome(
                tool_name=name,
                arguments=arguments,
                error=f"unknown tool: {name}",
            )
        try:
            jsonschema.validate(instance=arguments, schema=tool.parameters)
        except jsonschema.ValidationError as exc:
            return ToolOutcome(
                tool_name=name,
                arguments=arguments,
                error=f"invalid arguments: {_validation_detail(exc)}",
            )
        try:
            result = tool.handler(**arguments)
        except Exception as exc:
            return ToolOutcome(
                tool_name=name,
                arguments=arguments,
                error=f"{type(exc).__name__}: {exc}",
            )
        try:
            json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            return ToolOutcome(
                tool_name=name,
                arguments=arguments,
                error=f"tool returned a non-JSON result: {exc}",
            )
        return ToolOutcome(tool_name=name, arguments=arguments, result=result)
