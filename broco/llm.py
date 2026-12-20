"""Minimal Ollama HTTP client with streaming support."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from broco.config import Config, TierConfig

Message = dict[str, Any]
ToolSchema = dict[str, Any]

DEFAULT_TIMEOUT = 300.0


class ChatError(RuntimeError):
    """Raised when an Ollama chat request fails."""


class OllamaConnectionError(ChatError):
    """Raised when Ollama cannot be reached."""


class OllamaTimeoutError(ChatError):
    """Raised when an Ollama request times out."""


class ModelLoadError(ChatError):
    """Raised when a model is missing, cannot be loaded, or runs out of memory."""


class OllamaResponseError(ChatError):
    """Raised when Ollama returns a malformed or incomplete response."""


@dataclass(frozen=True)
class ChatMetrics:
    """Timing and token counts reported by Ollama."""

    total_duration_ms: int | None = None
    load_duration_ms: int | None = None
    prompt_tokens: int | None = None
    eval_tokens: int | None = None


@dataclass(frozen=True)
class ChatResult:
    """One completed assistant response."""

    content: str
    model: str
    thinking: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    metrics: ChatMetrics = field(default_factory=ChatMetrics)


class ChatClient(Protocol):
    """Interface for chat backends."""

    def chat(
        self,
        messages: list[Message],
        *,
        tier: TierConfig,
        tools: list[ToolSchema] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ChatResult: ...


def _ns_to_ms(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value // 1_000_000)


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except OSError:
        body = ""
    try:
        parsed: Any = json.loads(body)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return str(parsed["error"])
    return body.strip() or str(exc)


class OllamaClient:
    """Calls Ollama's `/api/chat` endpoint, streaming NDJSON chunks."""

    def __init__(self, config: Config, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.config = config
        self.timeout = timeout

    def list_models(self) -> set[str]:
        """Return the model names currently available in Ollama."""
        request = urllib.request.Request(f"{self.config.ollama_host}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=min(self.timeout, 10.0)) as response:
                raw: Any = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = _http_error_detail(exc)
            raise ChatError(f"Ollama request failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise OllamaTimeoutError(f"Ollama request timed out: {exc}") from exc
            raise OllamaConnectionError(f"Ollama request failed: {exc}") from exc
        except TimeoutError as exc:
            raise OllamaTimeoutError(f"Ollama request timed out: {exc}") from exc
        except OSError as exc:
            raise OllamaConnectionError(f"Ollama connection failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaResponseError("Ollama returned invalid JSON") from exc

        if not isinstance(raw, dict):
            raise OllamaResponseError("Ollama returned an unexpected response")
        models = raw.get("models")
        if not isinstance(models, list):
            raise OllamaResponseError("Ollama response is missing models")
        names: set[str] = set()
        for item in models:
            if isinstance(item, dict):
                for key in ("name", "model"):
                    value = item.get(key)
                    if isinstance(value, str):
                        names.add(value)
        return names

    def _ensure_model_available(self, model: str) -> None:
        models = self.list_models()
        if model in models:
            return
        if ":" not in model and f"{model}:latest" in models:
            return
        raise ModelLoadError(
            f"model '{model}' is not available in Ollama; pull it with: ollama pull {model}"
        )

    def chat(
        self,
        messages: list[Message],
        *,
        tier: TierConfig,
        tools: list[ToolSchema] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ChatResult:
        self._ensure_model_available(tier.model)

        payload: dict[str, Any] = {
            "model": tier.model,
            "messages": messages,
            "stream": True,
            "think": tier.think,
            "keep_alive": tier.keep_alive,
            "options": {"num_ctx": tier.num_ctx},
        }
        if tools:
            payload["tools"] = tools

        request = urllib.request.Request(
            f"{self.config.ollama_host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        model = tier.model
        done = False
        metric_values: dict[str, Any] = {}

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    if isinstance(raw_line, bytes):
                        line = raw_line.decode("utf-8").strip()
                    else:
                        line = str(raw_line).strip()
                    if not line:
                        continue
                    chunk = self._parse_chunk(line)
                    error = chunk.get("error")
                    if error:
                        raise ChatError(f"Ollama error: {error}")
                    if isinstance(chunk.get("model"), str):
                        model = str(chunk["model"])
                    message = chunk.get("message")
                    if isinstance(message, dict):
                        text = message.get("content")
                        if isinstance(text, str) and text:
                            content_parts.append(text)
                            if on_text is not None:
                                on_text(text)
                        thinking = message.get("thinking")
                        if isinstance(thinking, str) and thinking:
                            thinking_parts.append(thinking)
                        calls = message.get("tool_calls")
                        if isinstance(calls, list):
                            for call in calls:
                                if isinstance(call, dict):
                                    tool_calls.append(call)
                    for key in (
                        "total_duration",
                        "load_duration",
                        "prompt_eval_count",
                        "eval_count",
                    ):
                        if key in chunk:
                            metric_values[key] = chunk[key]
                    if chunk.get("done") is True:
                        done = True
        except urllib.error.HTTPError as exc:
            detail = _http_error_detail(exc)
            if exc.code in (404, 500):
                raise ModelLoadError(detail) from exc
            raise ChatError(f"Ollama request failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise OllamaTimeoutError(f"Ollama request timed out: {exc}") from exc
            raise OllamaConnectionError(f"Ollama request failed: {exc}") from exc
        except TimeoutError as exc:
            raise OllamaTimeoutError(f"Ollama request timed out: {exc}") from exc
        except OSError as exc:
            raise OllamaConnectionError(f"Ollama connection failed: {exc}") from exc

        if not done:
            raise OllamaResponseError("Ollama stream ended before completion")

        metrics = ChatMetrics(
            total_duration_ms=_ns_to_ms(metric_values.get("total_duration")),
            load_duration_ms=_ns_to_ms(metric_values.get("load_duration")),
            prompt_tokens=_token_count(metric_values.get("prompt_eval_count")),
            eval_tokens=_token_count(metric_values.get("eval_count")),
        )
        thinking_text = "".join(thinking_parts) if thinking_parts else None
        return ChatResult(
            content="".join(content_parts),
            model=model,
            thinking=thinking_text,
            tool_calls=tool_calls,
            metrics=metrics,
        )

    def _parse_chunk(self, line: str) -> dict[str, Any]:
        try:
            parsed: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError("Ollama returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise OllamaResponseError("Ollama returned an unexpected response")
        return parsed
