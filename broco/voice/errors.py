"""Error types for the optional voice subsystem."""

from __future__ import annotations


class VoiceError(RuntimeError):
    """Raised when voice processing fails."""


class VoiceNotInstalledError(VoiceError):
    """Raised when optional voice dependencies are not installed."""
