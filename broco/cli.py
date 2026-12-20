"""Command-line entry point for Broco."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace

from broco import __version__
from broco.agent import Agent
from broco.config import Config
from broco.llm import ChatError, OllamaClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="broco",
        description="Broco, a local-first personal AI assistant.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to send to the assistant")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--model", help="Override the Ollama model")
    parser.add_argument("--host", help="Override the Ollama host URL")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = Config.from_env()
    if args.model or args.host:
        config = replace(
            config,
            model=args.model or config.model,
            ollama_host=(args.host or config.ollama_host).rstrip("/"),
        )

    prompt = " ".join(args.prompt).strip()
    if not prompt:
        parser.print_help()
        return 0

    agent = Agent(OllamaClient(config))
    try:
        reply = agent.ask(prompt)
    except ChatError as exc:
        print(f"broco: {exc}", file=sys.stderr)
        return 1
    print(reply)
    return 0
