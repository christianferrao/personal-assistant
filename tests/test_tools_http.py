from __future__ import annotations

import io
import json
import urllib.error
from http.client import HTTPMessage
from typing import Any

import pytest

from broco.tools.http import ToolHttpError, fetch_json


class FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_fetch_json_success(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        assert request.full_url == "https://example.com/data"
        assert timeout == 10.0
        return FakeResponse(json.dumps({"ok": True}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert fetch_json("https://example.com/data") == {"ok": True}


def test_fetch_json_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "error",
            HTTPMessage(),
            io.BytesIO(json.dumps({"error": "server down"}).encode("utf-8")),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ToolHttpError, match="HTTP 500"):
        fetch_json("https://example.com/data")


def test_fetch_json_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ToolHttpError, match="request failed"):
        fetch_json("https://example.com/data")


def test_fetch_json_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse(b"not json")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ToolHttpError, match="invalid JSON"):
        fetch_json("https://example.com/data")
