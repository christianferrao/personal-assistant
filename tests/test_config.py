from __future__ import annotations

from pathlib import Path

import pytest

from broco.config import (
    DEFAULT_ADVANCED,
    DEFAULT_FAST,
    DEFAULT_MAIN,
    DEFAULT_MAX_NUM_CTX,
    DEFAULT_OLLAMA_HOST,
    Config,
    TierConfig,
    default_db_path,
)


def test_defaults() -> None:
    config = Config()
    assert config.ollama_host == DEFAULT_OLLAMA_HOST
    assert config.fast == DEFAULT_FAST
    assert config.main == DEFAULT_MAIN
    assert config.advanced == DEFAULT_ADVANCED
    assert config.main.model == "qwen3:8b"
    assert config.fast.enabled is False
    assert config.advanced.think is False
    assert config.num_parallel == 1
    assert config.max_num_ctx == DEFAULT_MAX_NUM_CTX
    assert config.db_path == default_db_path()


def test_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BROCO_OLLAMA_HOST", "http://localhost:9999/")
    monkeypatch.setenv("BROCO_MODEL_FAST", "fast-model")
    monkeypatch.setenv("BROCO_NUM_CTX_FAST", "2048")
    monkeypatch.setenv("BROCO_THINK_MAIN", "true")
    monkeypatch.setenv("BROCO_KEEP_ALIVE_ADVANCED", "0")
    monkeypatch.setenv("BROCO_ENABLED_FAST", "false")
    monkeypatch.setenv("BROCO_MAX_NUM_CTX", "32768")
    monkeypatch.setenv("BROCO_DB_PATH", str(tmp_path / "broco.db"))

    config = Config.from_env()

    assert config.ollama_host == "http://localhost:9999"
    assert config.fast.model == "fast-model"
    assert config.fast.num_ctx == 2048
    assert config.fast.enabled is False
    assert config.main.think is True
    assert config.advanced.keep_alive == 0
    assert config.max_num_ctx == 32768
    assert config.db_path == str(tmp_path / "broco.db")


def test_tier_num_ctx_cap() -> None:
    with pytest.raises(ValueError, match="num_ctx"):
        Config(main=TierConfig(model="m", num_ctx=DEFAULT_MAX_NUM_CTX + 1))


def test_configurable_max_num_ctx() -> None:
    config = Config(main=TierConfig(model="m", num_ctx=32768), max_num_ctx=32768)
    assert config.main.num_ctx == 32768


def test_invalid_values() -> None:
    with pytest.raises(ValueError):
        Config(ollama_host="")
    with pytest.raises(ValueError):
        Config(num_parallel=2)
    with pytest.raises(ValueError):
        Config(db_path="")
    with pytest.raises(ValueError):
        TierConfig(model="", num_ctx=1024)
    with pytest.raises(ValueError):
        TierConfig(model="m", num_ctx=0)
    with pytest.raises(ValueError):
        TierConfig(model="m", num_ctx=1024, keep_alive="")


def test_tier_lookup() -> None:
    config = Config()
    assert config.tier("fast") == config.fast
    assert config.tier("main") == config.main
    assert config.tier("advanced") == config.advanced


def test_invalid_env_bool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BROCO_THINK_FAST", "maybe")
    with pytest.raises(ValueError, match="BROCO_THINK_FAST"):
        Config.from_env()
