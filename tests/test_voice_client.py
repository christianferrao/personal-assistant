from __future__ import annotations

import io
import json
import urllib.error
import wave
from http.client import HTTPMessage
from typing import Any

import pytest

from broco.voice.client import (
    BackendClient,
    VoiceClientError,
    iter_sse,
    raw_to_wav,
    web_base_url,
)


class FakeResponse:
    def __init__(self, payload: bytes, *, lines: list[bytes] | None = None) -> None:
        self._payload = payload
        self._lines = lines
        self.status = 200

    def read(self) -> bytes:
        return self._payload

    def __iter__(self) -> Any:
        return iter(self._lines or [])

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_web_base_url() -> None:
    assert web_base_url({}) == "http://127.0.0.1:8000"
    assert (
        web_base_url({"BROCO_WEB_HOST": "0.0.0.0", "BROCO_WEB_PORT": "9000"})
        == "http://127.0.0.1:9000"
    )
    assert (
        web_base_url({"BROCO_WEB_HOST": "::", "BROCO_WEB_PORT": "9000"})
        == "http://127.0.0.1:9000"
    )


def test_client_from_env() -> None:
    client = BackendClient.from_env(
        {"BROCO_WEB_HOST": "localhost", "BROCO_WEB_PORT": "8080", "BROCO_WEB_TOKEN": " tok "}
    )
    assert client.base_url == "http://localhost:8080"
    assert client.token == "tok"


def test_iter_sse() -> None:
    lines = [
        b"event: delta\n",
        b'data: {"text": "Hel"}\n',
        b"\n",
        b"event: delta\n",
        b'data: {"text": "lo"}\n',
        b"\n",
        b"event: done\n",
        b'data: {"conversation_id": 3}\n',
        b"\n",
    ]
    assert list(iter_sse(lines)) == [
        ("delta", {"text": "Hel"}),
        ("delta", {"text": "lo"}),
        ("done", {"conversation_id": 3}),
    ]


def test_raw_to_wav() -> None:
    data = raw_to_wav(b"\x01\x00" * 80)
    with wave.open(io.BytesIO(data), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 16000
        assert wav_file.getnframes() == 80


def test_backend_client_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        item: dict[str, Any] = {
            "url": request.full_url,
            "method": request.get_method(),
            "headers": dict(request.header_items()),
            "timeout": timeout,
        }
        if request.data is not None:
            item["body"] = request.data
        captured.append(item)
        url = request.full_url
        if url.endswith("/api/voice/status"):
            return FakeResponse(
                json.dumps(
                    {"stt_available": True, "tts_available": True}
                ).encode("utf-8")
            )
        if url.endswith("/api/voice/transcribe"):
            return FakeResponse(json.dumps({"text": " hello "}).encode("utf-8"))
        if url.endswith("/api/voice/speak"):
            return FakeResponse(b"RIFFwav")
        if url.endswith("/api/chat"):
            lines = [
                b"event: delta\n",
                b'data: {"text": "Hi"}\n',
                b"\n",
                b"event: done\n",
                b'data: {"conversation_id": 7}\n',
                b"\n",
            ]
            return FakeResponse(b"", lines=lines)
        return FakeResponse(b'{"status": "ok"}')

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = BackendClient("http://127.0.0.1:8000", "secret")

    assert client.health() is True
    assert client.status()["stt_available"] is True
    assert client.transcribe(b"wav-bytes") == "hello"
    assert client.speak("hello") == b"RIFFwav"
    assert client.chat("hi", conversation_id=5) == ("Hi", 7)

    transcribe_request = next(
        item for item in captured if item["url"].endswith("/api/voice/transcribe")
    )
    assert transcribe_request["method"] == "POST"
    assert transcribe_request["headers"]["Authorization"] == "Bearer secret"
    assert transcribe_request["headers"]["Content-type"] == "audio/wav"
    assert transcribe_request["body"] == b"wav-bytes"


def test_backend_client_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_http_error(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(
            request.full_url,
            503,
            "error",
            HTTPMessage(),
            io.BytesIO(b'{"detail": "voice missing"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_http_error)
    client = BackendClient("http://127.0.0.1:8000")

    with pytest.raises(VoiceClientError, match="voice missing"):
        client.status()

    def fake_connection_error(request: Any, timeout: float) -> Any:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_connection_error)
    assert client.health() is False
    with pytest.raises(VoiceClientError, match="cannot reach Broco backend"):
        client.status()
