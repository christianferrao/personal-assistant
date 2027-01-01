from __future__ import annotations

from pathlib import Path

import pytest

from broco.voice.config import (
    VoiceConfig,
    default_stt_download_root,
    default_tts_model,
)


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "BROCO_STT_MODEL",
        "BROCO_STT_DEVICE",
        "BROCO_STT_COMPUTE_TYPE",
        "BROCO_STT_CPU_THREADS",
        "BROCO_STT_LANGUAGE",
        "BROCO_STT_DOWNLOAD_ROOT",
        "BROCO_TTS_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    config = VoiceConfig()

    assert config.stt_model == "base.en"
    assert config.stt_device == "cpu"
    assert config.stt_compute_type == "int8"
    assert config.stt_cpu_threads == 4
    assert config.stt_language == "en"
    assert config.stt_download_root == default_stt_download_root()
    assert config.tts_model == default_tts_model()


def test_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BROCO_STT_MODEL", "tiny.en")
    monkeypatch.setenv("BROCO_STT_DEVICE", "cpu")
    monkeypatch.setenv("BROCO_STT_COMPUTE_TYPE", "float32")
    monkeypatch.setenv("BROCO_STT_CPU_THREADS", "2")
    monkeypatch.setenv("BROCO_STT_LANGUAGE", "")
    monkeypatch.setenv("BROCO_STT_DOWNLOAD_ROOT", str(tmp_path / "whisper"))
    monkeypatch.setenv("BROCO_TTS_MODEL", str(tmp_path / "voice.onnx"))

    config = VoiceConfig.from_env()

    assert config.stt_model == "tiny.en"
    assert config.stt_compute_type == "float32"
    assert config.stt_cpu_threads == 2
    assert config.stt_language is None
    assert config.stt_download_root == str(tmp_path / "whisper")
    assert config.tts_model == str(tmp_path / "voice.onnx")


def test_invalid_values() -> None:
    with pytest.raises(ValueError):
        VoiceConfig(stt_model="")
    with pytest.raises(ValueError):
        VoiceConfig(stt_device="")
    with pytest.raises(ValueError):
        VoiceConfig(stt_compute_type="")
    with pytest.raises(ValueError):
        VoiceConfig(stt_cpu_threads=0)
    with pytest.raises(ValueError):
        VoiceConfig(stt_language=" ")
    with pytest.raises(ValueError):
        VoiceConfig(stt_download_root="")
    with pytest.raises(ValueError):
        VoiceConfig(tts_model=" ")
