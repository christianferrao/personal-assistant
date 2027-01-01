"""Local speech-to-text adapter using faster-whisper."""

from __future__ import annotations

import importlib.util
import io
import threading
import wave
from typing import Any, Protocol

from broco.voice.config import VoiceConfig
from broco.voice.errors import VoiceError, VoiceNotInstalledError


class SpeechToText(Protocol):
    @property
    def available(self) -> bool: ...

    def transcribe(self, wav_bytes: bytes) -> str: ...


def stt_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _wav_to_float32(wav_bytes: bytes) -> Any:
    """Decode recorded 16-bit, 16 kHz mono WAV bytes to a float32 array.

    Passing the decoded array to faster-whisper avoids its PyAV decoder
    dependency/compatibility path and is faster for our small recordings.
    """
    if not wav_bytes:
        raise VoiceError("empty audio")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            raw = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError) as exc:
        raise VoiceError(f"invalid WAV audio: {exc}") from exc
    if sample_width != 2:
        raise VoiceError("only 16-bit WAV audio is supported")
    if rate != 16000:
        raise VoiceError("WAV audio must be 16 kHz")
    try:
        import numpy as np
    except ImportError as exc:
        raise VoiceNotInstalledError(
            "Speech-to-text is not installed; run: uv pip install -e '.[voice]'"
        ) from exc
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (len(audio) // channels) * channels
        audio = audio[:usable].reshape(-1, channels).mean(axis=1)
    if audio.size == 0:
        raise VoiceError("empty audio")
    return audio


class FasterWhisperSTT:
    """Lazy-loaded faster-whisper model (CPU, greedy decoding for speed)."""

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self.config = config or VoiceConfig.from_env()
        self._model: Any | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return stt_available()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if not stt_available():
                raise VoiceNotInstalledError(
                    "Speech-to-text is not installed; run: uv pip install -e '.[voice]'"
                )
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover - availability checked above
                raise VoiceNotInstalledError(
                    "Speech-to-text is not installed; run: uv pip install -e '.[voice]'"
                ) from exc
            try:
                self._model = WhisperModel(
                    self.config.stt_model,
                    device=self.config.stt_device,
                    compute_type=self.config.stt_compute_type,
                    cpu_threads=self.config.stt_cpu_threads,
                    download_root=self.config.stt_download_root,
                )
            except Exception as exc:
                raise VoiceError(
                    f"Could not load speech-to-text model "
                    f"'{self.config.stt_model}': {exc}"
                ) from exc
        return self._model

    def transcribe(self, wav_bytes: bytes) -> str:
        audio = _wav_to_float32(wav_bytes)
        model = self._get_model()
        try:
            segments, _info = model.transcribe(
                audio,
                language=self.config.stt_language,
                beam_size=1,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise VoiceError(f"transcription failed: {exc}") from exc
        if not text:
            raise VoiceError("no speech recognized")
        return text
