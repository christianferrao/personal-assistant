from __future__ import annotations

import io
import json
import urllib.error
from http.client import HTTPMessage
from typing import Any

import pytest

from broco.config import Config, TierConfig
from broco.llm import (
    ChatError,
    ChatMetrics,
    ModelLoadError,
    OllamaClient,
    OllamaConnectionError,
    OllamaResponseError,
    OllamaTimeoutError,
)

TIER = TierConfig(model="qwen3:8b", num_ctx=8192, think=True, keep_alive="10m")


class FakeResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def read(self) -> bytes:
        return b"".join(self._lines)

    def __iter__(self) -> Any:
        return iter(self._lines)

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def ndjson(*chunks: dict[str, Any]) -> FakeResponse:
    return FakeResponse([json.dumps(chunk).encode("utf-8") + b"\n" for chunk in chunks])


def tags_response(*names: str) -> FakeResponse:
    payload = {"models": [{"name": name} for name in names]}
    return FakeResponse([json.dumps(payload).encode("utf-8")])


def capture_request(
    monkeypatch: pytest.MonkeyPatch,
    response: FakeResponse,
    *,
    models: tuple[str, ...] = ("qwen3:8b",),
) -> dict[str, Any]:
    captured: dict[str, Any] = {"requests": []}

    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        captured["requests"].append((request.full_url, request.get_method()))
        if request.full_url.endswith("/api/tags"):
            captured["tags_timeout"] = timeout
            return tags_response(*models)
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return response

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return captured


def raise_on_chat(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        if request.full_url.endswith("/api/tags"):
            return tags_response("qwen3:8b")
        raise error

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


def http_error(code: int, body: dict[str, Any]) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "http://127.0.0.1:11434/api/chat",
        code,
        "error",
        HTTPMessage(),
        io.BytesIO(json.dumps(body).encode("utf-8")),
    )


def test_chat_streams_content_and_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    response = ndjson(
        {
            "model": "qwen3:8b",
            "message": {"role": "assistant", "content": "Hel", "thinking": "plan"},
            "done": False,
        },
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": "lo"}, "done": False},
        {
            "model": "qwen3:8b",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "total_duration": 2_500_000_000,
            "load_duration": 500_000_000,
            "prompt_eval_count": 12,
            "eval_count": 3,
        },
    )
    captured = capture_request(monkeypatch, response)
    chunks: list[str] = []
    tools: list[dict[str, Any]] = [
        {"type": "function", "function": {"name": "x", "parameters": {}}}
    ]

    result = OllamaClient(Config(), timeout=42.0).chat(
        [{"role": "user", "content": "hello"}],
        tier=TIER,
        tools=tools,
        on_text=chunks.append,
    )

    assert result.content == "Hello"
    assert result.thinking == "plan"
    assert result.model == "qwen3:8b"
    assert result.tool_calls == []
    assert result.metrics == ChatMetrics(
        total_duration_ms=2500,
        load_duration_ms=500,
        prompt_tokens=12,
        eval_tokens=3,
    )
    assert chunks == ["Hel", "lo"]
    assert captured["requests"][0][0].endswith("/api/tags")
    assert captured["tags_timeout"] == 10.0
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["timeout"] == 42.0
    body = captured["body"]
    assert body["model"] == "qwen3:8b"
    assert body["stream"] is True
    assert body["think"] is True
    assert body["keep_alive"] == "10m"
    assert body["options"] == {"num_ctx": 8192}
    assert body["tools"] == tools


def test_chat_collects_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {"function": {"name": "current_time", "arguments": {}}}
    response = ndjson(
        {
            "model": "qwen3:8b",
            "message": {"role": "assistant", "content": "", "tool_calls": [call]},
            "done": False,
        },
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": ""}, "done": True},
    )
    capture_request(monkeypatch, response)

    result = OllamaClient(Config()).chat([{"role": "user", "content": "time"}], tier=TIER)

    assert result.tool_calls == [call]


def test_missing_model_fails_before_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = capture_request(monkeypatch, ndjson(), models=("qwen3:4b",))

    with pytest.raises(ModelLoadError, match="ollama pull qwen3:8b"):
        OllamaClient(Config()).chat([], tier=TIER)

    assert [request[0] for request in captured["requests"]] == [
        "http://127.0.0.1:11434/api/tags"
    ]


def test_missing_model_accepts_latest_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    response = ndjson(
        {
            "model": "qwen3:latest",
            "message": {"role": "assistant", "content": "ok"},
            "done": True,
        }
    )
    capture_request(monkeypatch, response, models=("qwen3:latest",))
    tier = TierConfig(model="qwen3", num_ctx=8192)
    result = OllamaClient(Config()).chat([], tier=tier)
    assert result.content == "ok"


def test_stream_error_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_request(monkeypatch, ndjson({"error": "model crashed"}))
    with pytest.raises(ChatError, match="model crashed"):
        OllamaClient(Config()).chat([], tier=TIER)


def test_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_request(monkeypatch, FakeResponse([b"not json\n"]))
    with pytest.raises(OllamaResponseError, match="invalid JSON"):
        OllamaClient(Config()).chat([], tier=TIER)


def test_stream_without_done(monkeypatch: pytest.MonkeyPatch) -> None:
    response = ndjson(
        {"model": "qwen3:8b", "message": {"role": "assistant", "content": "hi"}, "done": False}
    )
    capture_request(monkeypatch, response)
    with pytest.raises(OllamaResponseError, match="before completion"):
        OllamaClient(Config()).chat([], tier=TIER)


def test_model_not_found_http_404(monkeypatch: pytest.MonkeyPatch) -> None:
    raise_on_chat(monkeypatch, http_error(404, {"error": "model 'x' not found"}))
    with pytest.raises(ModelLoadError, match="not found"):
        OllamaClient(Config()).chat([], tier=TIER)


def test_model_load_failure_http_500(monkeypatch: pytest.MonkeyPatch) -> None:
    raise_on_chat(monkeypatch, http_error(500, {"error": "model requires more system memory"}))
    with pytest.raises(ModelLoadError, match="memory"):
        OllamaClient(Config()).chat([], tier=TIER)


def test_other_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    raise_on_chat(monkeypatch, http_error(502, {"error": "bad gateway"}))
    with pytest.raises(ChatError, match="502"):
        OllamaClient(Config()).chat([], tier=TIER)


def test_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(OllamaConnectionError):
        OllamaClient(Config()).chat([], tier=TIER)


def test_url_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(OllamaTimeoutError):
        OllamaClient(Config()).chat([], tier=TIER)


def test_read_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise TimeoutError("read timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(OllamaTimeoutError):
        OllamaClient(Config()).chat([], tier=TIER)


def test_list_models_invalid_response(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse([json.dumps({"unexpected": []}).encode("utf-8")])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(OllamaResponseError, match="models"):
        OllamaClient(Config()).list_models()
