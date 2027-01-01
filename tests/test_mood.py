from __future__ import annotations

import random

import pytest

from broco.mood import (
    DEFAULT_MOOD_PROVIDER,
    MOOD_BANDS,
    MOOD_PHRASES,
    CpuMoodProvider,
    Mood,
    StaticMoodProvider,
    build_system_prompt,
    mood_choices,
    normalized_cpu_load,
    sample_mood,
)


@pytest.mark.parametrize(
    ("load", "expected"),
    [
        (0.0, ("relaxed", "content", "chill")),
        (0.24, ("relaxed", "content", "chill")),
        (0.25, ("cheerful", "focused", "curious")),
        (0.59, ("cheerful", "focused", "curious")),
        (0.6, ("busy", "determined", "slightly distracted")),
        (1.19, ("busy", "determined", "slightly distracted")),
        (1.2, ("tired", "overworked", "a bit grumpy")),
        (10.0, ("tired", "overworked", "a bit grumpy")),
    ],
)
def test_mood_band_boundaries(load: float, expected: tuple[str, ...]) -> None:
    assert mood_choices(load) == expected


def test_mood_phrases_cover_all_bands() -> None:
    for _, names in MOOD_BANDS:
        for name in names:
            assert name in MOOD_PHRASES
            assert MOOD_PHRASES[name].endswith(".")


def test_normalized_cpu_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("broco.mood.os.getloadavg", lambda: (2.0, 1.0, 0.5))
    monkeypatch.setattr("broco.mood.os.cpu_count", lambda: 4)
    assert normalized_cpu_load() == pytest.approx(0.5)


def test_normalized_cpu_load_falls_back_to_proc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_oserror() -> tuple[float, float, float]:
        raise OSError("unsupported")

    monkeypatch.setattr("broco.mood.os.getloadavg", raise_oserror)
    monkeypatch.setattr("broco.mood._read_proc_loadavg", lambda: 1.5)
    monkeypatch.setattr("broco.mood.os.cpu_count", lambda: 3)
    assert normalized_cpu_load() == pytest.approx(0.5)


def test_normalized_cpu_load_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_oserror() -> tuple[float, float, float]:
        raise OSError("unsupported")

    monkeypatch.setattr("broco.mood.os.getloadavg", raise_oserror)
    monkeypatch.setattr("broco.mood._read_proc_loadavg", lambda: None)
    assert normalized_cpu_load() is None


def test_cpu_mood_provider_uses_neutral_when_load_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("broco.mood.normalized_cpu_load", lambda: None)
    mood = CpuMoodProvider(random.Random(1)).sample()
    assert mood == Mood("neutral", MOOD_PHRASES["neutral"])


def test_cpu_mood_provider_picks_from_band(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("broco.mood.normalized_cpu_load", lambda: 2.0)
    mood = CpuMoodProvider(random.Random(7)).sample()
    assert mood.name in mood_choices(2.0)
    assert mood.phrase == MOOD_PHRASES[mood.name]


def test_sample_mood_is_deterministic_with_seed() -> None:
    first = sample_mood(0.1, random.Random(42))
    second = sample_mood(0.1, random.Random(42))
    assert first == second
    assert first.name in mood_choices(0.1)


def test_static_mood_provider_returns_fixed_mood() -> None:
    mood = Mood("focused", "I feel focused.")
    assert StaticMoodProvider(mood).sample() == mood


def test_build_system_prompt_contains_mood_and_guard() -> None:
    mood = Mood("focused", "I feel focused and ready to help right now.")
    prompt = build_system_prompt("BASE PROMPT", mood)

    assert prompt.startswith("BASE PROMPT\n\n")
    assert mood.phrase in prompt
    assert "never say that you lack feelings" in prompt
    assert "only flavour" in prompt
    assert "tool results" in prompt
    assert "CPU load" in prompt


def test_default_mood_provider_is_cpu_based() -> None:
    assert isinstance(DEFAULT_MOOD_PROVIDER, CpuMoodProvider)
