from __future__ import annotations

import json
from typing import Any

import pytest

from broco.config import Config
from broco.llm import ChatError, OllamaClient


class FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_chat_success(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse(json.dumps({"message": {"content": "hi there"}}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = OllamaClient(Config(num_ctx=8192), timeout=5.0)
    result = client.chat([{"role": "user", "content": "hello"}])

    assert result == "hi there"
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["timeout"] == 5.0
    body = captured["body"]
    assert body["model"] == "huihui_ai/qwen3-abliterated:14b"
    assert body["stream"] is False
    assert body["options"] == {"num_ctx": 8192}
    assert body["messages"] == [{"role": "user", "content": "hello"}]


def test_chat_missing_content(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse(b"{}")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ChatError, match="message.content"):
        OllamaClient(Config()).chat([{"role": "user", "content": "hello"}])


def test_chat_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse(b"not json")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ChatError, match="invalid JSON"):
        OllamaClient(Config()).chat([{"role": "user", "content": "hello"}])
