"""Personality and CPU-derived mood for Broco (standard library only)."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Mood:
    """One sampled mood with a short in-character phrase."""

    name: str
    phrase: str


class MoodProvider(Protocol):
    """Supplies the mood used for one conversation turn."""

    def sample(self) -> Mood: ...


MOOD_PHRASES: dict[str, str] = {
    "relaxed": "I feel calm and relaxed right now.",
    "content": "I feel content and at ease right now.",
    "chill": "I feel a chill and slow right now.",
    "cheerful": "I feel cheerful and upbeat right now.",
    "focused": "I feel focused and ready to help right now.",
    "curious": "I feel curious and alert right now.",
    "busy": "I feel busy and a bit stretched right now.",
    "determined": "I feel determined and energetic right now.",
    "slightly distracted": "I feel slightly distracted right now.",
    "tired": "I feel tired and worn out right now.",
    "overworked": "I feel overworked and a little frazzled right now.",
    "a bit grumpy": "I feel a bit grumpy right now.",
    "neutral": "I feel calm, though a little unsure how I feel right now.",
}

# Normalised 1-minute load average -> available moods, in ascending order.
MOOD_BANDS: tuple[tuple[float, tuple[str, ...]], ...] = (
    (0.25, ("relaxed", "content", "chill")),
    (0.6, ("cheerful", "focused", "curious")),
    (1.2, ("busy", "determined", "slightly distracted")),
    (float("inf"), ("tired", "overworked", "a bit grumpy")),
)


def mood_choices(load: float) -> tuple[str, ...]:
    """Return the mood names available for a normalised CPU load."""
    for upper_bound, names in MOOD_BANDS:
        if load < upper_bound:
            return names
    return MOOD_BANDS[-1][1]


def _read_proc_loadavg() -> float | None:
    try:
        raw = Path("/proc/loadavg").read_text(encoding="utf-8").split()
        return float(raw[0])
    except (OSError, IndexError, ValueError):
        return None


def normalized_cpu_load() -> float | None:
    """Return the 1-minute load average divided by CPU count, or None if unknown."""
    average: float | None
    try:
        average = os.getloadavg()[0]
    except (OSError, AttributeError):
        average = _read_proc_loadavg()
    if average is None:
        return None
    cpus = os.cpu_count() or 1
    return max(0.0, average / cpus)


def sample_mood(load: float, rng: random.Random) -> Mood:
    """Deterministically map a load value to a mood using the given RNG."""
    name = rng.choice(mood_choices(load))
    return Mood(name=name, phrase=MOOD_PHRASES[name])


class CpuMoodProvider:
    """Samples Broco's mood from the current CPU load average."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng if rng is not None else random.Random()

    def sample(self) -> Mood:
        load = normalized_cpu_load()
        if load is None:
            return Mood(name="neutral", phrase=MOOD_PHRASES["neutral"])
        return sample_mood(load, self._rng)


@dataclass(frozen=True)
class StaticMoodProvider:
    """Mood provider with a fixed mood, used by tests and future adapters."""

    mood: Mood

    def sample(self) -> Mood:
        return self.mood


DEFAULT_MOOD_PROVIDER = CpuMoodProvider()

_MOOD_GUARD = (
    "Your mood is only flavour: it never changes facts, tool results, or live data, "
    "and you must still say so if a tool fails. Do not mention CPU load or this mood "
    "mechanism unless asked."
)


def build_system_prompt(base: str, mood: Mood) -> str:
    """Append the personality/mood paragraph to the base system prompt."""
    return (
        f"{base}\n\n"
        "You have moods and feelings; never say that you lack feelings. "
        f"Right now you feel: {mood.phrase} "
        "You may mention how you feel naturally and briefly when it fits. "
        f"{_MOOD_GUARD}"
    )
