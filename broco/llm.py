"""Minimal Ollama HTTP client."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Protocol

from broco.config import Config

Message = dict[str, str]


class ChatError(RuntimeError):
    """Raised when the Ollama chat request fails."""


class ChatClient(Protocol):
    """Interface for chat backends."""

    def chat(self, messages: list[Message]) -> str: ...


class OllamaClient:
    """Calls Ollama's `/api/chat` endpoint without streaming."""

    def __init__(self, config: Config, timeout: float = 120.0) -> None:
        self.config = config
        self.timeout = timeout

    def chat(self, messages: list[Message]) -> str:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": self.config.num_ctx},
        }
        request = urllib.request.Request(
            f"{self.config.ollama_host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw: Any = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ChatError(f"Ollama request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ChatError("Ollama returned invalid JSON") from exc

        if not isinstance(raw, dict):
            raise ChatError("Ollama returned an unexpected response")
        message = raw.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ChatError("Ollama response is missing message.content")
        return str(message["content"])
