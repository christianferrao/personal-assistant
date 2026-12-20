from __future__ import annotations

import pytest

from broco import __version__
from broco.cli import main
from broco.llm import ChatError


def test_no_prompt_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: broco" in capsys.readouterr().out


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_prompt_prints_reply(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_ask(self: object, prompt: str) -> str:
        return f"echo: {prompt}"

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["hello", "world"]) == 0
    assert capsys.readouterr().out == "echo: hello world\n"


def test_chat_error_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_ask(self: object, prompt: str) -> str:
        raise ChatError("boom")

    monkeypatch.setattr("broco.cli.Agent.ask", fake_ask)
    assert main(["hello"]) == 1
    assert "boom" in capsys.readouterr().err
