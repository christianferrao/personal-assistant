from __future__ import annotations

import pytest

from broco.config import (
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_OLLAMA_HOST,
    MAX_NUM_CTX,
    Config,
)


def test_defaults() -> None:
    config = Config()
    assert config.ollama_host == DEFAULT_OLLAMA_HOST
    assert config.model == DEFAULT_MODEL
    assert config.num_ctx == DEFAULT_NUM_CTX
    assert config.num_parallel == 1


def test_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BROCO_OLLAMA_HOST", "http://localhost:9999/")
    monkeypatch.setenv("BROCO_MODEL", "test-model")
    monkeypatch.setenv("BROCO_NUM_CTX", "4096")
    config = Config.from_env()
    assert config.ollama_host == "http://localhost:9999"
    assert config.model == "test-model"
    assert config.num_ctx == 4096


def test_num_ctx_cap() -> None:
    with pytest.raises(ValueError, match="num_ctx"):
        Config(num_ctx=MAX_NUM_CTX + 1)


def test_invalid_values() -> None:
    with pytest.raises(ValueError):
        Config(ollama_host="")
    with pytest.raises(ValueError):
        Config(model="")
    with pytest.raises(ValueError):
        Config(num_ctx=0)
    with pytest.raises(ValueError):
        Config(num_parallel=2)
