from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from broco.storage import (
    SCHEMA_VERSION,
    ConversationNotFoundError,
    Storage,
    StorageError,
)


def test_schema_created_with_version(tmp_path: Path) -> None:
    path = tmp_path / "broco.db"
    with Storage(path):
        pass

    conn = sqlite3.connect(path)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()

    assert version == SCHEMA_VERSION
    assert {"conversations", "messages", "routing_decisions", "tool_calls"} <= tables


def test_conversation_and_message_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "broco.db"
    with Storage(path) as storage:
        conversation_id = storage.create_conversation("hello")
        storage.add_message(conversation_id, "user", "hi")
        storage.add_message(
            conversation_id,
            "assistant",
            "hello",
            model="qwen3:8b",
            thinking="hmm",
        )
        conversation = storage.get_conversation(conversation_id)
        messages = storage.get_messages(conversation_id)
        conversations = storage.list_conversations()

    assert conversation is not None
    assert conversation.title == "hello"
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[1].model == "qwen3:8b"
    assert messages[1].thinking == "hmm"
    assert [item.id for item in conversations] == [conversation_id]


def test_persistence_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "broco.db"
    with Storage(path) as storage:
        conversation_id = storage.create_conversation("saved")
        storage.add_message(conversation_id, "user", "remember me")

    with Storage(path) as storage:
        assert storage.get_conversation(conversation_id) is not None
        assert [m.content for m in storage.get_messages(conversation_id)] == ["remember me"]


def test_add_message_unknown_conversation(tmp_path: Path) -> None:
    with Storage(tmp_path / "broco.db") as storage, pytest.raises(ConversationNotFoundError):
        storage.add_message(999, "user", "hi")


def test_newer_schema_version_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broco.db"
    with Storage(path):
        pass

    conn = sqlite3.connect(path)
    try:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(StorageError, match="newer"):
        Storage(path)


def test_routing_decision_roundtrip(tmp_path: Path) -> None:
    with Storage(tmp_path / "broco.db") as storage:
        conversation_id = storage.create_conversation("routing")
        message_id = storage.add_message(
            conversation_id,
            "assistant",
            "reply",
            model="qwen3:8b",
        )
        storage.add_routing_decision(
            message_id,
            "main",
            "qwen3:8b",
            "rule:default",
            "default conversational model",
            is_override=False,
            duration_ms=1200,
            load_ms=300,
            prompt_tokens=20,
            eval_tokens=5,
        )
        decisions = storage.get_routing_decisions(message_id)
        tier = storage.get_conversation_tier(conversation_id)

    assert tier == "main"
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.message_id == message_id
    assert decision.tier == "main"
    assert decision.model == "qwen3:8b"
    assert decision.rule == "rule:default"
    assert decision.reason == "default conversational model"
    assert decision.is_override is False
    assert decision.duration_ms == 1200
    assert decision.load_ms == 300
    assert decision.prompt_tokens == 20
    assert decision.eval_tokens == 5


def test_conversation_tier_uses_latest_decision(tmp_path: Path) -> None:
    with Storage(tmp_path / "broco.db") as storage:
        conversation_id = storage.create_conversation("switch")
        first_message = storage.add_message(conversation_id, "assistant", "one")
        storage.add_routing_decision(
            first_message, "fast", "qwen3:4b", "rule:fast_signal", "fast"
        )
        second_message = storage.add_message(conversation_id, "assistant", "two")
        storage.add_routing_decision(
            second_message, "advanced", "14b", "rule:advanced_signal", "complex"
        )
        assert storage.get_conversation_tier(conversation_id) == "advanced"


def test_conversation_tier_none_without_decision(tmp_path: Path) -> None:
    with Storage(tmp_path / "broco.db") as storage:
        conversation_id = storage.create_conversation("empty")
        assert storage.get_conversation_tier(conversation_id) is None


def test_routing_decision_unknown_message(tmp_path: Path) -> None:
    with Storage(tmp_path / "broco.db") as storage, pytest.raises(StorageError, match="not found"):
        storage.add_routing_decision(
            999,
            "main",
            "qwen3:8b",
            "rule:default",
            "default",
        )


def test_tool_call_roundtrip(tmp_path: Path) -> None:
    with Storage(tmp_path / "broco.db") as storage:
        conversation_id = storage.create_conversation("tools")
        message_id = storage.add_message(
            conversation_id, "assistant", "reply", model="qwen3:8b"
        )
        storage.add_tool_call(
            message_id,
            "current_time",
            {},
            result={"date": "2026-12-20"},
            status="ok",
            started_at="2026-12-20T12:00:00+00:00",
            finished_at="2026-12-20T12:00:01+00:00",
        )
        storage.add_tool_call(
            message_id,
            "weather",
            {"location": "Paris"},
            status="error",
            error="network down",
            started_at="2026-12-20T12:00:02+00:00",
            finished_at="2026-12-20T12:00:03+00:00",
        )
        calls = storage.get_tool_calls(message_id)

    assert len(calls) == 2
    first = calls[0]
    assert first.tool_name == "current_time"
    assert first.arguments == {}
    assert first.result == {"date": "2026-12-20"}
    assert first.status == "ok"
    assert first.error is None
    assert first.finished_at == "2026-12-20T12:00:01+00:00"
    second = calls[1]
    assert second.tool_name == "weather"
    assert second.arguments == {"location": "Paris"}
    assert second.result is None
    assert second.status == "error"
    assert second.error == "network down"


def test_tool_call_unknown_message(tmp_path: Path) -> None:
    with Storage(tmp_path / "broco.db") as storage, pytest.raises(StorageError, match="not found"):
        storage.add_tool_call(
            999,
            "current_time",
            {},
            started_at="2026-12-20T12:00:00+00:00",
        )
