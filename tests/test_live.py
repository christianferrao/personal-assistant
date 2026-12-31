from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from broco.agent import Agent
from broco.config import Config
from broco.llm import OllamaClient
from broco.storage import Storage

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


def test_live_current_time_tool_loop(tmp_path: Path) -> None:
    config = Config()
    models = _ollama_models(config.ollama_host)
    if models is None:
        pytest.skip("Ollama is not reachable")
    if config.main.model not in models:
        pytest.skip(f"model {config.main.model} is not pulled")

    with Storage(tmp_path / "broco.db") as storage:
        agent = Agent(OllamaClient(config, timeout=120.0), storage, config)
        chunks: list[str] = []
        reply = agent.ask(
            "What time is it right now? Use the current_time tool.",
            on_text=chunks.append,
        )
        stored_calls = storage.get_tool_calls(reply.message_id)

    assert reply.tool_calls
    assert any(call.tool_name == "current_time" for call in reply.tool_calls)
    assert stored_calls
    assert any(call.status == "ok" for call in stored_calls)
    assert reply.content.strip()
    assert "".join(chunks) == reply.content
