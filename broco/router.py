"""Deterministic model routing for Broco.

The router is intentionally rule-based: no extra model call per message.
Explicit overrides win, then deterministic signals, then session affinity,
then the default tier (main).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from broco.config import TIER_NAMES, Config, TierName

_COMMAND_RE = re.compile(r"^/(fast|deep)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)

_TOOL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "weather",
        re.compile(
            r"\b(weather|forecast|temperature|rain|raining|snow|snowing|sunny|"
            r"humidity|wind)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "search",
        re.compile(
            r"\b(search|google|look up|find online|browse|web search|internet)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "time/date",
        re.compile(
            r"\b(what time|what's the time|current time|time is it|what date|"
            r"what's the date|today's date|current date|date is it)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "news",
        re.compile(r"\b(latest news|news about|current events)\b", re.IGNORECASE),
    ),
)

_TOOL_INTENT_TOOLS: dict[str, tuple[str, ...]] = {
    "weather": ("weather",),
    "search": ("web_search",),
    "time/date": ("current_time",),
    "news": ("web_search",),
}

_ADVANCED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "depth request",
        re.compile(
            r"\b(think hard|think deeply|deep dive|in[- ]depth|thorough|thoroughly|"
            r"detailed analysis|carefully)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "proof",
        re.compile(r"\b(prove|proof|derive|derivation|theorem)\b", re.IGNORECASE),
    ),
    (
        "design/comparison",
        re.compile(
            r"\b(design|architect|architecture|system design|trade[- ]?offs?|"
            r"compare|comparison|pros and cons)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "debugging",
        re.compile(
            r"\b(debug|root cause|stack trace|traceback|troubleshoot)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "planning",
        re.compile(
            r"\b(multi[- ]step|step[- ]by[- ]step|roadmap|migration plan|"
            r"plan (a|the|for)|strategy)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "analysis",
        re.compile(
            r"\b(analy[sz]e|analysis|critically|evaluate|optimi[sz]e|refactor)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "escalation",
        re.compile(
            r"\b(that'?s wrong|not right|not what i asked|try again|rethink|"
            r"reconsider|better answer|more thorough|be more precise)\b",
            re.IGNORECASE,
        ),
    ),
)

_MAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "recipe",
        re.compile(
            r"\b(recipe|recipes|cook|cooking|meal|dinner|lunch|breakfast)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "content task",
        re.compile(
            r"\b(write|generate|create|draft|compose|summari[sz]e|translate|rewrite)\b",
            re.IGNORECASE,
        ),
    ),
)

_GREETING_RE = re.compile(
    r"^(hi|hello|hey|good (morning|afternoon|evening)|how are you|thanks|"
    r"thank you|bye|goodbye|ok|okay|cool|great|nice|yes|no)\b",
    re.IGNORECASE,
)

_SHORT_SIMPLE_RE = re.compile(
    r"^(what|what's|who|who's|when|where|which|is|are|does|do|can|explain|"
    r"define|tell me)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingDecision:
    """Why a request was sent to a tier/model."""

    tier: TierName
    model: str
    rule: str
    reason: str
    is_override: bool = False
    tool_intent: bool = False


def parse_prompt_command(text: str) -> tuple[TierName | None, str]:
    """Extract a leading `/fast` or `/deep` command from a prompt."""
    stripped = text.strip()
    match = _COMMAND_RE.match(stripped)
    if match is None:
        return None, stripped
    command = match.group(1).lower()
    tier: TierName = "fast" if command == "fast" else "advanced"
    remainder = (match.group(2) or "").strip()
    return tier, remainder


def _first_match(
    patterns: tuple[tuple[str, re.Pattern[str]], ...], text: str
) -> str | None:
    for name, pattern in patterns:
        if pattern.search(text):
            return name
    return None


def has_tool_intent(text: str) -> str | None:
    return _first_match(_TOOL_PATTERNS, text)


def expected_tools(text: str) -> set[str]:
    """Return the tool names required for live-data intents in a prompt."""
    expected: set[str] = set()
    for name, pattern in _TOOL_PATTERNS:
        if pattern.search(text):
            expected.update(_TOOL_INTENT_TOOLS[name])
    return expected


def advanced_signal(text: str) -> str | None:
    matched = _first_match(_ADVANCED_PATTERNS, text)
    if matched is not None:
        return matched
    words = text.split()
    if len(text) >= 280 or len(words) >= 50:
        return "long prompt"
    if text.count("?") >= 2 and len(words) >= 12:
        return "multi-part question"
    return None


def main_signal(text: str) -> str | None:
    return _first_match(_MAIN_PATTERNS, text)


def fast_signal(text: str) -> str | None:
    stripped = text.strip()
    words = stripped.split()
    if _GREETING_RE.match(stripped) and len(words) <= 5:
        return "greeting"
    if len(words) <= 7 and _SHORT_SIMPLE_RE.match(stripped):
        return "short simple request"
    return None


class Router:
    """Chooses a tier/model for a prompt using deterministic rules."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def route(
        self,
        prompt: str,
        *,
        conversation_tier: TierName | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
    ) -> RoutingDecision:
        text = prompt.strip()
        if not text:
            raise ValueError("prompt must not be empty")

        tool_intent = has_tool_intent(text)

        if tier_override is not None:
            model = model_override if model_override else self.config.tier(tier_override).model
            return RoutingDecision(
                tier=tier_override,
                model=model,
                rule="override:tier",
                reason=f"explicit {tier_override} tier override",
                is_override=True,
                tool_intent=tool_intent is not None,
            )

        if model_override is not None:
            return RoutingDecision(
                tier="main",
                model=model_override,
                rule="override:model",
                reason="explicit model override",
                is_override=True,
                tool_intent=tool_intent is not None,
            )

        if tool_intent is not None:
            return self._decision(
                "main",
                "rule:tool_intent",
                f"tool-related request ({tool_intent}) uses the main tier",
                tool_intent=True,
            )

        advanced_match = advanced_signal(text)
        if advanced_match is not None:
            if self.config.advanced.enabled:
                return self._decision(
                    "advanced",
                    "rule:advanced_signal",
                    f"complex request ({advanced_match})",
                )
            return self._decision(
                "main",
                "rule:fallback_disabled",
                "advanced tier is disabled; using main",
            )

        main_match = main_signal(text)
        if main_match is not None:
            return self._decision(
                "main",
                "rule:main_signal",
                f"task suited to main tier ({main_match})",
            )

        if conversation_tier is not None:
            if conversation_tier == "fast" and self.config.fast.enabled:
                return self._decision(
                    "fast",
                    "rule:session_affinity",
                    "continue conversation on fast tier",
                )
            if conversation_tier == "fast":
                return self._decision(
                    "main",
                    "rule:fallback_disabled",
                    "fast tier is disabled; using main",
                )
            if conversation_tier == "advanced" and self.config.advanced.enabled:
                return self._decision(
                    "advanced",
                    "rule:session_affinity",
                    "continue conversation on advanced tier",
                )
            if conversation_tier == "advanced":
                return self._decision(
                    "main",
                    "rule:fallback_disabled",
                    "advanced tier is disabled; using main",
                )
            if conversation_tier == "main":
                return self._decision(
                    "main",
                    "rule:session_affinity",
                    "continue conversation on main tier",
                )

        fast_match = fast_signal(text)
        if fast_match is not None:
            if self.config.fast.enabled:
                return self._decision(
                    "fast",
                    "rule:fast_signal",
                    f"fast request ({fast_match})",
                )
            return self._decision(
                "main",
                "rule:fallback_disabled",
                "fast tier is disabled; using main",
            )

        return self._decision("main", "rule:default", "default conversational model")

    def _decision(
        self,
        tier: TierName,
        rule: str,
        reason: str,
        *,
        tool_intent: bool = False,
    ) -> RoutingDecision:
        return RoutingDecision(
            tier=tier,
            model=self.config.tier(tier).model,
            rule=rule,
            reason=reason,
            tool_intent=tool_intent,
        )


def normalize_tier(value: str | None) -> TierName | None:
    """Return a valid tier name or None for unknown values."""
    if value in TIER_NAMES:
        return value
    return None
