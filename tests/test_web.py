from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from broco.config import Config, TierConfig
from broco.llm import ChatError, ChatResult, Message
from broco.web import create_app, is_loopback_host, validate_bind


class FakeChatClient:
    def __init__(self, results: list[ChatResult | Exception]) -> None:
        self.results = results
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[Message],
        *,
        tier: TierConfig,
        tools: Any = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ChatResult:
        self.calls.append(
            {"messages": list(messages), "tier": tier, "tools": tools}
        )
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        if on_text is not None and result.content:
            on_text(result.content)
        return result


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event = "message"
        data_parts: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data_parts.append(line[5:].strip())
        if data_parts:
            events.append((event, json.loads("\n".join(data_parts))))
    return events


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(db_path=str(tmp_path / "broco.db"))


def test_index_and_static_files(config: Config) -> None:
    client = TestClient(create_app(config))

    index = client.get("/")
    assert index.status_code == 200
    assert "Broco" in index.text
    assert "viewport" in index.text

    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "readSse" in script.text

    style = client.get("/static/style.css")
    assert style.status_code == 200
    assert "@media" in style.text

    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/health").json() == {"status": "ok"}


def test_tiers_endpoint(config: Config) -> None:
    client = TestClient(create_app(config))

    response = client.get("/api/tiers")

    assert response.status_code == 200
    tiers = response.json()
    assert [tier["name"] for tier in tiers] == ["fast", "main", "advanced"]
    assert tiers[0]["model"] == "qwen3:4b"
    assert tiers[0]["enabled"] is False
    assert tiers[1]["model"] == "qwen3:8b"


def test_chat_streams_and_persists(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeChatClient([ChatResult(content="Hello from web", model="qwen3:8b")])
    monkeypatch.setattr("broco.web.OllamaClient", lambda cfg: fake)
    client = TestClient(create_app(config))

    response = client.post(
        "/api/chat",
        json={"prompt": "How does TCP congestion control work?"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    deltas = [data["text"] for event, data in events if event == "delta"]
    assert "".join(deltas) == "Hello from web"
    done = next(data for event, data in events if event == "done")
    assert done["conversation_id"] == 1
    assert done["tier"] == "main"
    assert done["model"] == "qwen3:8b"
    assert "mood" in done
    assert done["tool_calls"] == []

    conversations = client.get("/api/conversations").json()
    assert len(conversations) == 1
    assert conversations[0]["title"] == "How does TCP congestion control work?"

    detail = client.get(f"/api/conversations/{done['conversation_id']}").json()
    assert [message["role"] for message in detail["messages"]] == [
        "user",
        "assistant",
    ]
    assistant = detail["messages"][1]
    assert assistant["content"] == "Hello from web"
    assert assistant["model"] == "qwen3:8b"
    assert assistant["routing"]["tier"] == "main"
    assert assistant["tool_calls"] == []


def test_chat_resumes_conversation(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeChatClient(
        [
            ChatResult(content="first reply", model="qwen3:8b"),
            ChatResult(content="second reply", model="qwen3:8b"),
        ]
    )
    monkeypatch.setattr("broco.web.OllamaClient", lambda cfg: fake)
    client = TestClient(create_app(config))

    first = parse_sse(
        client.post("/api/chat", json={"prompt": "How does TCP work?"}).text
    )
    first_done = next(data for event, data in first if event == "done")
    second = parse_sse(
        client.post(
            "/api/chat",
            json={
                "prompt": "Tell me more",
                "conversation_id": first_done["conversation_id"],
            },
        ).text
    )
    second_done = next(data for event, data in second if event == "done")

    assert second_done["conversation_id"] == first_done["conversation_id"]
    detail = client.get(
        f"/api/conversations/{first_done['conversation_id']}"
    ).json()
    assert [message["content"] for message in detail["messages"]] == [
        "How does TCP work?",
        "first reply",
        "Tell me more",
        "second reply",
    ]


def test_chat_tier_override(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeChatClient([ChatResult(content="fast reply", model="qwen3:4b")])
    monkeypatch.setattr("broco.web.OllamaClient", lambda cfg: fake)
    client = TestClient(create_app(config))

    response = client.post(
        "/api/chat",
        json={"prompt": "hello", "tier": "fast"},
    )
    events = parse_sse(response.text)
    done = next(data for event, data in events if event == "done")

    assert done["tier"] == "fast"
    assert done["model"] == "qwen3:4b"
    assert fake.calls[0]["tier"].model == "qwen3:4b"
    assert fake.calls[0]["tools"] is None


def test_chat_tool_calls_in_history(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeChatClient(
        [
            ChatResult(
                content="",
                model="qwen3:8b",
                tool_calls=[{"function": {"name": "current_time", "arguments": {}}}],
            ),
            ChatResult(content="It is time.", model="qwen3:8b"),
        ]
    )
    monkeypatch.setattr("broco.web.OllamaClient", lambda cfg: fake)
    client = TestClient(create_app(config))

    response = client.post("/api/chat", json={"prompt": "What time is it?"})
    events = parse_sse(response.text)
    done = next(data for event, data in events if event == "done")

    assert done["tool_calls"] == [{"tool_name": "current_time", "status": "ok"}]
    detail = client.get(f"/api/conversations/{done['conversation_id']}").json()
    assistant = detail["messages"][1]
    assert assistant["content"] == "It is time."
    assert len(assistant["tool_calls"]) == 1
    tool_call = assistant["tool_calls"][0]
    assert tool_call["tool_name"] == "current_time"
    assert tool_call["status"] == "ok"
    assert "local_iso" in tool_call["result"]


def test_chat_validation_errors(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeChatClient([])
    monkeypatch.setattr("broco.web.OllamaClient", lambda cfg: fake)
    client = TestClient(create_app(config))

    assert client.post("/api/chat", json={"prompt": "   "}).status_code == 400
    assert (
        client.post(
            "/api/chat",
            json={"prompt": "hi", "conversation_id": 999},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/chat",
            json={"prompt": "hi", "tier": "unknown"},
        ).status_code
        == 422
    )
    assert client.get("/api/conversations/999").status_code == 404


def test_chat_stream_error_event(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeChatClient([ChatError("Ollama is down")])
    monkeypatch.setattr("broco.web.OllamaClient", lambda cfg: fake)
    client = TestClient(create_app(config))

    response = client.post("/api/chat", json={"prompt": "hello"})
    events = parse_sse(response.text)

    assert response.status_code == 200
    assert not any(event == "done" for event, _ in events)
    error = next(data for event, data in events if event == "error")
    assert "Ollama is down" in error["error"]


def test_auth_required(config: Config, tmp_path: Path) -> None:
    auth_config = Config(
        db_path=str(tmp_path / "auth.db"),
        web_token="secret",
    )
    client = TestClient(create_app(auth_config))

    assert client.get("/").status_code == 200
    assert client.get("/api/auth").json() == {
        "auth_required": True,
        "authenticated": False,
    }
    assert client.get("/api/tiers").status_code == 401
    assert client.get("/api/conversations").status_code == 401
    assert client.post("/api/chat", json={"prompt": "hi"}).status_code == 401
    assert client.post("/api/login", json={"token": "wrong"}).status_code == 401

    login = client.post("/api/login", json={"token": "secret"})
    assert login.status_code == 200
    assert client.get("/api/auth").json()["authenticated"] is True
    assert client.get("/api/tiers").status_code == 200

    client.post("/api/logout")
    assert client.get("/api/conversations").status_code == 401

    bearer_client = TestClient(create_app(auth_config))
    response = bearer_client.get(
        "/api/tiers",
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 200


def test_auth_disabled_without_token(config: Config) -> None:
    client = TestClient(create_app(config))

    assert client.get("/api/auth").json() == {
        "auth_required": False,
        "authenticated": True,
    }
    assert client.post("/api/login", json={"token": "anything"}).status_code == 200
    assert client.get("/api/tiers").status_code == 200


def test_bind_security() -> None:
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("localhost")
    assert is_loopback_host("::1")
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("192.168.1.20")

    validate_bind("127.0.0.1", None)
    validate_bind("0.0.0.0", "secret")
    with pytest.raises(ValueError, match="BROCO_WEB_TOKEN"):
        validate_bind("0.0.0.0", None)
    with pytest.raises(ValueError, match="BROCO_WEB_TOKEN"):
        validate_bind("192.168.1.20", None)
