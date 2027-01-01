"""Runtime configuration for Broco."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

TierName = Literal["fast", "main", "advanced"]
TIER_NAMES: tuple[TierName, ...] = ("fast", "main", "advanced")

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_FAST_MODEL = "qwen3:4b"
DEFAULT_MAIN_MODEL = "qwen3:8b"
DEFAULT_ADVANCED_MODEL = "huihui_ai/qwen3-abliterated:14b"
DEFAULT_NUM_PARALLEL = 1
DEFAULT_MAX_NUM_CTX = 16384
DEFAULT_KEEP_ALIVE = "5m"
DEFAULT_SEARCH_PROVIDER = "ddgs"
DEFAULT_WEB_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 8000


def default_db_path() -> str:
    """Return the default SQLite database path in the XDG data directory."""
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data_home) if xdg_data_home else Path.home() / ".local" / "share"
    return str(base / "broco" / "broco.db")


def _parse_keep_alive(raw: str) -> str | int:
    value = raw.strip()
    if not value:
        raise ValueError("keep_alive must not be empty")
    try:
        return int(value)
    except ValueError:
        return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false)")


@dataclass(frozen=True)
class TierConfig:
    """Settings for one model tier."""

    model: str
    num_ctx: int
    think: bool = False
    keep_alive: str | int = DEFAULT_KEEP_ALIVE
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        if self.num_ctx <= 0:
            raise ValueError("num_ctx must be positive")
        if isinstance(self.keep_alive, str) and not self.keep_alive.strip():
            raise ValueError("keep_alive must not be empty")


DEFAULT_FAST = TierConfig(model=DEFAULT_FAST_MODEL, num_ctx=4096, think=False, enabled=False)
DEFAULT_MAIN = TierConfig(model=DEFAULT_MAIN_MODEL, num_ctx=8192, think=False)
DEFAULT_ADVANCED = TierConfig(model=DEFAULT_ADVANCED_MODEL, num_ctx=8192, think=False)


def _tier_from_env(name: str, default: TierConfig) -> TierConfig:
    prefix = name.upper()
    model = os.environ.get(f"BROCO_MODEL_{prefix}", default.model)
    num_ctx = int(os.environ.get(f"BROCO_NUM_CTX_{prefix}", str(default.num_ctx)))
    think = _env_bool(f"BROCO_THINK_{prefix}", default.think)
    keep_alive_raw = os.environ.get(f"BROCO_KEEP_ALIVE_{prefix}")
    keep_alive = default.keep_alive if keep_alive_raw is None else _parse_keep_alive(keep_alive_raw)
    enabled = _env_bool(f"BROCO_ENABLED_{prefix}", default.enabled)
    return TierConfig(
        model=model,
        num_ctx=num_ctx,
        think=think,
        keep_alive=keep_alive,
        enabled=enabled,
    )


@dataclass(frozen=True)
class Config:
    """Configuration derived from defaults and environment variables."""

    ollama_host: str = DEFAULT_OLLAMA_HOST
    fast: TierConfig = DEFAULT_FAST
    main: TierConfig = DEFAULT_MAIN
    advanced: TierConfig = DEFAULT_ADVANCED
    num_parallel: int = DEFAULT_NUM_PARALLEL
    max_num_ctx: int = DEFAULT_MAX_NUM_CTX
    db_path: str = field(default_factory=default_db_path)
    location: str | None = None
    search_provider: str = DEFAULT_SEARCH_PROVIDER
    searxng_url: str | None = None
    web_host: str = DEFAULT_WEB_HOST
    web_port: int = DEFAULT_WEB_PORT
    web_token: str | None = None
    mood_enabled: bool = True

    def __post_init__(self) -> None:
        if not self.ollama_host:
            raise ValueError("ollama_host must not be empty")
        if self.max_num_ctx <= 0:
            raise ValueError("max_num_ctx must be positive")
        if self.num_parallel != 1:
            raise ValueError("num_parallel must be 1 (OLLAMA_NUM_PARALLEL=1)")
        if not self.db_path:
            raise ValueError("db_path must not be empty")
        if self.location is not None and not self.location.strip():
            raise ValueError("location must not be empty")
        if not self.search_provider.strip():
            raise ValueError("search_provider must not be empty")
        if self.searxng_url is not None and not self.searxng_url.strip():
            raise ValueError("searxng_url must not be empty")
        if not self.web_host.strip():
            raise ValueError("web_host must not be empty")
        if not 1 <= self.web_port <= 65535:
            raise ValueError("web_port must be between 1 and 65535")
        if self.web_token is not None and not self.web_token.strip():
            raise ValueError("web_token must not be empty")
        for tier_name, tier in (
            ("fast", self.fast),
            ("main", self.main),
            ("advanced", self.advanced),
        ):
            if tier.num_ctx > self.max_num_ctx:
                raise ValueError(
                    f"{tier_name} num_ctx must be <= {self.max_num_ctx} "
                    "(set BROCO_MAX_NUM_CTX for larger machines)"
                )

    def tier(self, name: TierName) -> TierConfig:
        """Return the configuration for a named tier."""
        if name == "fast":
            return self.fast
        if name == "main":
            return self.main
        return self.advanced

    @staticmethod
    def _load_env_file() -> None:
        project_env = Path(__file__).resolve().parent.parent / ".env"
        if project_env.is_file():
            load_dotenv(project_env, override=False)
            return
        cwd_env = Path.cwd() / ".env"
        if cwd_env.is_file():
            load_dotenv(cwd_env, override=False)

    @classmethod
    def from_env(cls) -> Config:
        """Build a config from environment variables, falling back to defaults."""
        cls._load_env_file()

        location_raw = os.environ.get("BROCO_LOCATION")
        location = (
            location_raw.strip() if location_raw and location_raw.strip() else None
        )
        searxng_raw = os.environ.get("BROCO_SEARXNG_URL")
        searxng_url = (
            searxng_raw.strip().rstrip("/")
            if searxng_raw and searxng_raw.strip()
            else None
        )
        web_token_raw = os.environ.get("BROCO_WEB_TOKEN")
        web_token = (
            web_token_raw.strip() if web_token_raw and web_token_raw.strip() else None
        )
        return cls(
            ollama_host=os.environ.get("BROCO_OLLAMA_HOST", DEFAULT_OLLAMA_HOST).rstrip("/"),
            fast=_tier_from_env("fast", DEFAULT_FAST),
            main=_tier_from_env("main", DEFAULT_MAIN),
            advanced=_tier_from_env("advanced", DEFAULT_ADVANCED),
            num_parallel=int(os.environ.get("BROCO_NUM_PARALLEL", str(DEFAULT_NUM_PARALLEL))),
            max_num_ctx=int(os.environ.get("BROCO_MAX_NUM_CTX", str(DEFAULT_MAX_NUM_CTX))),
            db_path=os.environ.get("BROCO_DB_PATH", default_db_path()),
            location=location,
            search_provider=os.environ.get(
                "BROCO_SEARCH_PROVIDER", DEFAULT_SEARCH_PROVIDER
            ),
            searxng_url=searxng_url,
            web_host=os.environ.get("BROCO_WEB_HOST", DEFAULT_WEB_HOST),
            web_port=int(os.environ.get("BROCO_WEB_PORT", str(DEFAULT_WEB_PORT))),
            web_token=web_token,
            mood_enabled=_env_bool("BROCO_MOOD_ENABLED", True),
        )
