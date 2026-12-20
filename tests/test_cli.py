from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from broco import __version__
from broco.agent import Agent, Reply
from broco.cli import main
from broco.config import TierName
from broco.llm import ChatError, ChatMetrics
from broco.router import RoutingDecision
from broco.storage import ConversationNotFoundError, Storage


@pytest.fixture(autouse=True)
def isolated_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    db_path = tmp_path / "broco.db"
    monkeypatch.setenv("BROCO_DB_PATH", str(db_path))
    return db_path


def make_reply(conversation_id: int, content: str, model: str = "qwen3:8b") -> Reply:
    return Reply(
        conversation_id=conversation_id,
        message_id=2,
        content=content,
        model=model,
        decision=RoutingDecision(
            tier="main",
            model=model,
            rule="rule:default",
            reason="test",
        ),
        metrics=ChatMetrics(),
    )


def test_no_prompt_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: broco" in capsys.readouterr().out


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_prompt_streams_reply(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    def fake_ask(
        self: Agent,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        captured["prompt"] = prompt
        captured["conversation_id"] = conversation_id
        captured["tier_override"] = tier_override
        captured["model_override"] = model_override
        if on_text is not None:
            on_text("hello ")
            on_text("world")
        return make_reply(7, "hello world")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["hello", "world"]) == 0
    out, err = capsys.readouterr()
    assert captured["prompt"] == "hello world"
    assert captured["conversation_id"] is None
    assert captured["tier_override"] is None
    assert captured["model_override"] is None
    assert out == "hello world\n"
    assert "conversation 7" in err


def test_model_override(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    def fake_ask(
        self: Agent,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        captured["tier_override"] = tier_override
        captured["model_override"] = model_override
        return make_reply(1, "ok", "custom:1b")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["--model", "custom:1b", "hi"]) == 0
    capsys.readouterr()
    assert captured["model_override"] == "custom:1b"
    assert captured["tier_override"] is None


def test_fast_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    def fake_ask(
        self: Agent,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        captured["tier_override"] = tier_override
        return make_reply(1, "ok", "qwen3:4b")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["--fast", "design a system"]) == 0
    capsys.readouterr()
    assert captured["tier_override"] == "fast"


def test_deep_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    def fake_ask(
        self: Agent,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        captured["tier_override"] = tier_override
        return make_reply(1, "ok", "huihui_ai/qwen3-abliterated:14b")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["--deep", "hi"]) == 0
    capsys.readouterr()
    assert captured["tier_override"] == "advanced"


def test_fast_and_deep_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--fast", "--deep", "hi"])
    assert excinfo.value.code == 2


def test_list_conversations(
    isolated_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with Storage(isolated_db) as storage:
        conversation_id = storage.create_conversation("saved chat")

    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert str(conversation_id) in out
    assert "saved chat" in out


def test_list_empty(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list"]) == 0
    assert "No conversations." in capsys.readouterr().out


def test_resume_conversation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}

    def fake_ask(
        self: Agent,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        captured["conversation_id"] = conversation_id
        if on_text is not None:
            on_text("reply")
        return make_reply(conversation_id or 0, "reply")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["-c", "42", "continue"]) == 0
    out, err = capsys.readouterr()
    assert captured["conversation_id"] == 42
    assert out == "reply\n"
    assert err == ""


def test_unknown_conversation_returns_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-c", "999", "hi"]) == 1
    assert "not found" in capsys.readouterr().err


def test_command_only_prompt_returns_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["/fast"]) == 1
    assert "prompt" in capsys.readouterr().err


def test_chat_error_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_ask(
        self: Agent,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        raise ChatError("boom")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["hello"]) == 1
    assert "boom" in capsys.readouterr().err


def test_conversation_not_found_error_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_ask(
        self: Agent,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        raise ConversationNotFoundError("missing")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["hello"]) == 1
    assert "missing" in capsys.readouterr().err
