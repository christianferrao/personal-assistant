from __future__ import annotations

import json
import urllib.request

import pytest

from broco.config import Config
from broco.llm import OllamaClient

pytestmark = pytest.mark.live


def _ollama_models(host: str) -> set[str] | None:
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except OSError:
        return None
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return None
    return {
        str(item.get("name"))
        for item in models
        if isinstance(item, dict) and item.get("name") is not None
    }


def test_live_main_model_chat_streams() -> None:
    config = Config()
    models = _ollama_models(config.ollama_host)
    if models is None:
        pytest.skip("Ollama is not reachable")
    if config.main.model not in models:
        pytest.skip(f"model {config.main.model} is not pulled")

    chunks: list[str] = []
    result = OllamaClient(config, timeout=120.0).chat(
        [{"role": "user", "content": "Reply with the single word: hello"}],
        tier=config.main,
        on_text=chunks.append,
    )

    assert result.content.strip()
    assert "".join(chunks) == result.content
    assert result.model
