"""Runtime configuration for Broco."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "huihui_ai/qwen3-abliterated:14b"
DEFAULT_NUM_CTX = 16384
MAX_NUM_CTX = 16384
DEFAULT_NUM_PARALLEL = 1


@dataclass(frozen=True)
class Config:
    """Configuration derived from defaults and environment variables."""

    ollama_host: str = DEFAULT_OLLAMA_HOST
    model: str = DEFAULT_MODEL
    num_ctx: int = DEFAULT_NUM_CTX
    num_parallel: int = DEFAULT_NUM_PARALLEL

    def __post_init__(self) -> None:
        if not self.ollama_host:
            raise ValueError("ollama_host must not be empty")
        if not self.model:
            raise ValueError("model must not be empty")
        if self.num_ctx <= 0:
            raise ValueError("num_ctx must be positive")
        if self.num_ctx > MAX_NUM_CTX:
            raise ValueError(f"num_ctx must be <= {MAX_NUM_CTX} for 16 GB RAM machines")
        if self.num_parallel != 1:
            raise ValueError("num_parallel must be 1 (OLLAMA_NUM_PARALLEL=1)")

    @classmethod
    def from_env(cls) -> Config:
        """Build a config from environment variables, falling back to defaults."""
        return cls(
            ollama_host=os.environ.get("BROCO_OLLAMA_HOST", DEFAULT_OLLAMA_HOST).rstrip("/"),
            model=os.environ.get("BROCO_MODEL", DEFAULT_MODEL),
            num_ctx=int(os.environ.get("BROCO_NUM_CTX", str(DEFAULT_NUM_CTX))),
            num_parallel=int(os.environ.get("BROCO_NUM_PARALLEL", str(DEFAULT_NUM_PARALLEL))),
        )
