"""Configuration for optional speech-to-text and text-to-speech adapters."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def data_dir() -> Path:
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data_home) if xdg_data_home else Path.home() / ".local" / "share"
    return base / "broco"


def default_stt_download_root() -> str:
    return str(data_dir() / "models" / "whisper")


def default_tts_model() -> str:
    return str(data_dir() / "voices" / "en_US-amy-medium.onnx")


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value is not None and value.strip() else default


@dataclass(frozen=True)
class VoiceConfig:
    """Voice-specific settings, separate from the core text configuration."""

    stt_model: str = "base.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_cpu_threads: int = 4
    stt_language: str | None = "en"
    stt_download_root: str = field(default_factory=default_stt_download_root)
    tts_model: str = field(default_factory=default_tts_model)

    def __post_init__(self) -> None:
        if not self.stt_model.strip():
            raise ValueError("stt_model must not be empty")
        if not self.stt_device.strip():
            raise ValueError("stt_device must not be empty")
        if not self.stt_compute_type.strip():
            raise ValueError("stt_compute_type must not be empty")
        if self.stt_cpu_threads <= 0:
            raise ValueError("stt_cpu_threads must be positive")
        if self.stt_language is not None and not self.stt_language.strip():
            raise ValueError("stt_language must not be empty")
        if not self.stt_download_root.strip():
            raise ValueError("stt_download_root must not be empty")
        if not self.tts_model.strip():
            raise ValueError("tts_model must not be empty")

    @classmethod
    def from_env(cls) -> VoiceConfig:
        language_raw = os.environ.get("BROCO_STT_LANGUAGE")
        if language_raw is None:
            language: str | None = "en"
        else:
            stripped = language_raw.strip()
            language = stripped if stripped else None
        return cls(
            stt_model=_env_str("BROCO_STT_MODEL", "base.en"),
            stt_device=_env_str("BROCO_STT_DEVICE", "cpu"),
            stt_compute_type=_env_str("BROCO_STT_COMPUTE_TYPE", "int8"),
            stt_cpu_threads=int(os.environ.get("BROCO_STT_CPU_THREADS", "4")),
            stt_language=language,
            stt_download_root=_env_str(
                "BROCO_STT_DOWNLOAD_ROOT", default_stt_download_root()
            ),
            tts_model=_env_str("BROCO_TTS_MODEL", default_tts_model()),
        )
