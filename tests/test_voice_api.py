from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from broco.config import Config
from broco.voice import routes as voice_routes
from broco.voice.errors import VoiceError, VoiceNotInstalledError
from broco.web import create_app


def make_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 160)
    return buffer.getvalue()


class FakeSTT:
    available = True

    def __init__(
        self,
        *,
        result: str = "hello world",
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[bytes] = []

    def transcribe(self, wav_bytes: bytes) -> str:
        self.calls.append(wav_bytes)
        if self.error is not None:
            raise self.error
        return self.result


class FakeTTS:
    available = True

    def __init__(
        self,
        *,
        audio: bytes = b"RIFF\x00\x00\x00\x00WAVEfake-audio",
        error: Exception | None = None,
    ) -> None:
        self.audio = audio
        self.error = error
        self.calls: list[str] = []

    def synthesize(self, text: str) -> bytes:
        self.calls.append(text)
        if self.error is not None:
            raise self.error
        return self.audio


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(db_path=str(tmp_path / "broco.db"))


def test_voice_status_transcribe_and_speak(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    stt = FakeSTT()
    tts = FakeTTS()
    client = TestClient(create_app(config, stt=stt, tts=tts))
    wav = make_wav()

    status = client.get("/api/voice/status")
    assert status.status_code == 200
    payload = status.json()
    assert payload["stt_available"] is True
    assert payload["tts_available"] is True
    assert payload["stt_model"]

    transcribed = client.post(
        "/api/voice/transcribe",
        content=wav,
        headers={"Content-Type": "audio/wav"},
    )
    assert transcribed.status_code == 200
    assert transcribed.json() == {"text": "hello world"}
    assert stt.calls == [wav]

    spoken = client.post("/api/voice/speak", json={"text": "hello there"})
    assert spoken.status_code == 200
    assert spoken.headers["content-type"].startswith("audio/wav")
    assert spoken.content == tts.audio
    assert tts.calls == ["hello there"]


def test_voice_status_reports_unavailable(config: Config) -> None:
    stt = FakeSTT()
    tts = FakeTTS()
    stt.available = False
    tts.available = False
    client = TestClient(create_app(config, stt=stt, tts=tts))

    payload = client.get("/api/voice/status").json()

    assert payload["stt_available"] is False
    assert payload["tts_available"] is False


def test_voice_transcribe_validation(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    stt = FakeSTT()
    client = TestClient(create_app(config, stt=stt, tts=FakeTTS()))
    wav = make_wav()

    assert (
        client.post(
            "/api/voice/transcribe",
            content=wav,
            headers={"Content-Type": "text/plain"},
        ).status_code
        == 415
    )
    assert (
        client.post(
            "/api/voice/transcribe",
            content=b"",
            headers={"Content-Type": "audio/wav"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/voice/transcribe",
            content=b"not a wav file",
            headers={"Content-Type": "audio/wav"},
        ).status_code
        == 400
    )

    monkeypatch.setattr(voice_routes, "MAX_AUDIO_BYTES", 64)
    assert (
        client.post(
            "/api/voice/transcribe",
            content=wav,
            headers={"Content-Type": "audio/wav"},
        ).status_code
        == 413
    )
    assert stt.calls == []


def test_voice_speak_validation(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    tts = FakeTTS()
    client = TestClient(create_app(config, stt=FakeSTT(), tts=tts))

    assert client.post("/api/voice/speak", json={"text": "   "}).status_code == 400
    monkeypatch.setattr(voice_routes, "MAX_TTS_CHARS", 5)
    assert (
        client.post("/api/voice/speak", json={"text": "too long"}).status_code == 400
    )
    assert tts.calls == []


def test_voice_errors(config: Config) -> None:
    not_installed = TestClient(
        create_app(
            config,
            stt=FakeSTT(error=VoiceNotInstalledError("missing stt")),
            tts=FakeTTS(error=VoiceNotInstalledError("missing tts")),
        )
    )
    wav = make_wav()
    assert (
        not_installed.post(
            "/api/voice/transcribe",
            content=wav,
            headers={"Content-Type": "audio/wav"},
        ).status_code
        == 503
    )
    assert not_installed.post("/api/voice/speak", json={"text": "hi"}).status_code == 503

    failing = TestClient(
        create_app(
            config,
            stt=FakeSTT(error=VoiceError("bad recording")),
            tts=FakeTTS(error=VoiceError("bad voice")),
        )
    )
    assert (
        failing.post(
            "/api/voice/transcribe",
            content=wav,
            headers={"Content-Type": "audio/wav"},
        ).status_code
        == 500
    )
    assert failing.post("/api/voice/speak", json={"text": "hi"}).status_code == 500


def test_voice_requires_auth(tmp_path: Path) -> None:
    config = Config(db_path=str(tmp_path / "auth.db"), web_token="secret")
    stt = FakeSTT()
    tts = FakeTTS()
    client = TestClient(create_app(config, stt=stt, tts=tts))

    assert client.get("/api/voice/status").status_code == 401
    assert (
        client.post(
            "/api/voice/transcribe",
            content=make_wav(),
            headers={"Content-Type": "audio/wav"},
        ).status_code
        == 401
    )
    assert client.post("/api/voice/speak", json={"text": "hi"}).status_code == 401

    headers: dict[str, Any] = {"Authorization": "Bearer secret"}
    assert client.get("/api/voice/status", headers=headers).status_code == 200
    assert (
        client.post(
            "/api/voice/transcribe",
            content=make_wav(),
            headers={**headers, "Content-Type": "audio/wav"},
        ).status_code
        == 200
    )
