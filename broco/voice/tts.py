"""Local text-to-speech adapter using Piper."""

from __future__ import annotations

import importlib.util
import io
import threading
import wave
from pathlib import Path
from typing import Any, Protocol

from broco.voice.config import VoiceConfig
from broco.voice.errors import VoiceError, VoiceNotInstalledError


class TextToSpeech(Protocol):
    @property
    def available(self) -> bool: ...

    def synthesize(self, text: str) -> bytes: ...


def tts_available() -> bool:
    return (
        importlib.util.find_spec("piper_tts") is not None
        or importlib.util.find_spec("piper") is not None
    )


class PiperTTS:
    """Lazy-loaded Piper voice producing 16-bit mono WAV bytes."""

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self.config = config or VoiceConfig.from_env()
        self._voice: Any | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return tts_available()

    def _get_voice(self) -> Any:
        if self._voice is not None:
            return self._voice
        with self._lock:
            if self._voice is not None:
                return self._voice
            if not tts_available():
                raise VoiceNotInstalledError(
                    "Text-to-speech is not installed; run: uv pip install -e '.[voice]'"
                )
            try:
                try:
                    from piper_tts import PiperVoice
                except ImportError:
                    from piper import PiperVoice  # type: ignore[no-redef]
            except ImportError as exc:  # pragma: no cover - availability checked above
                raise VoiceNotInstalledError(
                    "Text-to-speech is not installed; run: uv pip install -e '.[voice]'"
                ) from exc
            model_path = Path(self.config.tts_model).expanduser()
            if not model_path.is_file():
                raise VoiceError(
                    f"Piper voice model not found: {model_path}. Download a voice with "
                    "python -m piper_tts.download_voices --download-dir "
                    f"'{model_path.parent}' en_US-amy-medium"
                )
            try:
                self._voice = PiperVoice.load(model_path)
            except Exception as exc:
                raise VoiceError(f"Could not load Piper voice: {exc}") from exc
        return self._voice

    def synthesize(self, text: str) -> bytes:
        content = text.strip()
        if not content:
            raise VoiceError("text must not be empty")
        voice = self._get_voice()
        buffer = io.BytesIO()
        try:
            with wave.open(buffer, "wb") as wav_file:
                voice.synthesize_wav(content, wav_file)
        except Exception as exc:
            raise VoiceError(f"speech synthesis failed: {exc}") from exc
        data = buffer.getvalue()
        if len(data) <= 44:
            raise VoiceError("speech synthesis produced no audio")
        return data
