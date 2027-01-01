"""Stdlib HTTP and audio helpers for the push-to-talk desktop app."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import wave
from collections.abc import Iterable, Iterator, Mapping
from typing import Any


class VoiceClientError(RuntimeError):
    """Raised for desktop voice client, HTTP, or audio failures."""


def web_base_url(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    host = source.get("BROCO_WEB_HOST", "127.0.0.1").strip() or "127.0.0.1"
    if host in {"0.0.0.0", "::", "[::]"}:
        host = "127.0.0.1"
    port = source.get("BROCO_WEB_PORT", "8000").strip() or "8000"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except OSError:
        body = ""
    try:
        parsed: Any = json.loads(body)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("detail"), str):
        return str(parsed["detail"])
    return body.strip() or f"HTTP {exc.code}"


def iter_sse(lines: Iterable[bytes | str]) -> Iterator[tuple[str, dict[str, Any]]]:
    event = "message"
    data_lines: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r\n")
        if not line:
            if data_lines:
                try:
                    parsed: Any = json.loads("\n".join(data_lines))
                except json.JSONDecodeError as exc:
                    raise VoiceClientError("invalid SSE data from backend") from exc
                yield event, parsed if isinstance(parsed, dict) else {"value": parsed}
            event = "message"
            data_lines = []
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if data_lines:
        try:
            parsed = json.loads("\n".join(data_lines))
        except json.JSONDecodeError as exc:
            raise VoiceClientError("invalid SSE data from backend") from exc
        yield event, parsed if isinstance(parsed, dict) else {"value": parsed}


class BackendClient:
    """Minimal HTTP client for the Broco FastAPI backend."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        *,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BackendClient:
        source = os.environ if env is None else env
        token_raw = source.get("BROCO_WEB_TOKEN")
        token = token_raw.strip() if token_raw and token_raw.strip() else None
        return cls(web_base_url(source), token)

    def _request(
        self,
        path: str,
        *,
        method: str = "GET",
        data: bytes | None = None,
        content_type: str | None = None,
        timeout: float | None = None,
    ) -> Any:
        headers: dict[str, str] = {}
        if content_type is not None:
            headers["Content-Type"] = content_type
        if self.token is not None:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            return urllib.request.urlopen(
                request, timeout=self.timeout if timeout is None else timeout
            )
        except urllib.error.HTTPError as exc:
            raise VoiceClientError(_http_error_detail(exc)) from exc
        except urllib.error.URLError as exc:
            raise VoiceClientError(
                f"cannot reach Broco backend at {self.base_url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise VoiceClientError("Broco backend request timed out") from exc
        except OSError as exc:
            raise VoiceClientError(f"backend connection failed: {exc}") from exc

    def health(self, timeout: float = 2.0) -> bool:
        try:
            with self._request("/health", timeout=timeout) as response:
                return bool(response.status == 200)
        except VoiceClientError:
            return False

    def status(self) -> dict[str, Any]:
        with self._request("/api/voice/status", timeout=5.0) as response:
            raw: Any = json.loads(response.read().decode("utf-8"))
        if not isinstance(raw, dict):
            raise VoiceClientError("backend returned an invalid voice status")
        return raw

    def transcribe(self, wav_bytes: bytes) -> str:
        with self._request(
            "/api/voice/transcribe",
            method="POST",
            data=wav_bytes,
            content_type="audio/wav",
            timeout=120.0,
        ) as response:
            raw: Any = json.loads(response.read().decode("utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
            raise VoiceClientError("backend returned an invalid transcript")
        return str(raw["text"]).strip()

    def speak(self, text: str) -> bytes:
        payload = json.dumps({"text": text}).encode("utf-8")
        with self._request(
            "/api/voice/speak",
            method="POST",
            data=payload,
            content_type="application/json",
            timeout=120.0,
        ) as response:
            audio = response.read()
        if not isinstance(audio, bytes) or not audio:
            raise VoiceClientError("backend returned no audio")
        return audio

    def chat(
        self,
        prompt: str,
        conversation_id: int | None = None,
        tier: str = "auto",
    ) -> tuple[str, int | None]:
        payload = json.dumps(
            {"prompt": prompt, "conversation_id": conversation_id, "tier": tier}
        ).encode("utf-8")
        chunks: list[str] = []
        result_conversation_id = conversation_id
        done = False
        with self._request(
            "/api/chat",
            method="POST",
            data=payload,
            content_type="application/json",
            timeout=300.0,
        ) as response:
            for event, data in iter_sse(response):
                if event == "delta":
                    chunks.append(str(data.get("text", "")))
                elif event == "done":
                    done = True
                    raw_id = data.get("conversation_id")
                    if isinstance(raw_id, int):
                        result_conversation_id = raw_id
                elif event == "error":
                    raise VoiceClientError(str(data.get("error", "chat failed")))
        if not done:
            raise VoiceClientError("chat stream ended before completion")
        return "".join(chunks), result_conversation_id


def raw_to_wav(
    raw: bytes,
    *,
    rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    frame_size = channels * sample_width
    if frame_size > 0 and len(raw) % frame_size:
        raw = raw[: len(raw) - (len(raw) % frame_size)]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(rate)
        wav_file.writeframes(raw)
    return buffer.getvalue()


def find_recorder() -> list[str] | None:
    if shutil.which("parec"):
        return [
            "parec",
            "--rate=16000",
            "--channels=1",
            "--format=s16le",
            "--latency-msec=100",
            "--raw",
        ]
    if shutil.which("arecord"):
        return [
            "arecord",
            "-q",
            "-f",
            "S16_LE",
            "-r",
            "16000",
            "-c",
            "1",
            "-t",
            "raw",
        ]
    return None


def find_player() -> list[str] | None:
    for name, args in (
        ("paplay", ["paplay"]),
        ("pw-play", ["pw-play"]),
        ("aplay", ["aplay", "-q"]),
    ):
        if shutil.which(name):
            return args
    return None


class AudioRecorder:
    """Records raw 16 kHz mono PCM using parec/arecord and returns WAV bytes."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None
        self._file: Any | None = None
        self._path: str | None = None

    @property
    def recording(self) -> bool:
        return self._process is not None

    def start(self) -> None:
        if self._process is not None:
            return
        command = find_recorder()
        if command is None:
            raise VoiceClientError(
                "No audio recorder found; install pulseaudio-utils or alsa-utils"
            )
        fd, path = tempfile.mkstemp(prefix="broco-rec-", suffix=".raw")
        self._path = path
        self._file = os.fdopen(fd, "wb")
        try:
            self._process = subprocess.Popen(
                command,
                stdout=self._file,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self._cleanup()
            raise VoiceClientError(f"could not start audio recorder: {exc}") from exc

    def _stop_process(self) -> None:
        process = self._process
        if process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=2)
        self._process = None

    def stop(self) -> bytes:
        if self._process is None:
            raise VoiceClientError("not recording")
        self._stop_process()
        if self._file is not None:
            self._file.close()
            self._file = None
        path = self._path
        self._path = None
        if path is None:
            raise VoiceClientError("recording failed")
        try:
            with open(path, "rb") as handle:
                raw = handle.read()
        except OSError as exc:
            raise VoiceClientError(f"could not read recording: {exc}") from exc
        finally:
            with contextlib.suppress(OSError):
                os.unlink(path)
        if not raw:
            raise VoiceClientError("no audio was recorded (check microphone permission)")
        return raw_to_wav(raw)

    def cancel(self) -> None:
        self._stop_process()
        self._cleanup()

    def _cleanup(self) -> None:
        if self._file is not None:
            with contextlib.suppress(OSError):
                self._file.close()
            self._file = None
        if self._path is not None:
            with contextlib.suppress(OSError):
                os.unlink(self._path)
            self._path = None


def play_wav(wav_bytes: bytes) -> None:
    command = find_player()
    if command is None:
        raise VoiceClientError(
            "No audio player found; install pulseaudio-utils or alsa-utils"
        )
    fd, path = tempfile.mkstemp(prefix="broco-tts-", suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(wav_bytes)
        try:
            subprocess.run(
                [*command, path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=120,
            )
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
            raise VoiceClientError(f"audio playback failed: {stderr.strip()}") from exc
        except subprocess.TimeoutExpired as exc:
            raise VoiceClientError("audio playback timed out") from exc
        except OSError as exc:
            raise VoiceClientError(f"could not start audio player: {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)
