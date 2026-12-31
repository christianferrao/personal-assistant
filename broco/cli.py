"""Command-line entry point for Broco."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace

from broco import __version__
from broco.agent import Agent
from broco.config import Config, TierName
from broco.llm import ChatError, OllamaClient
from broco.log import configure_logging
from broco.storage import ConversationNotFoundError, Storage, StorageError

configure_logging()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="broco",
        description="Broco, a local-first personal AI assistant.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to send to the assistant")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--model", help="Override the model for this run")
    model_group.add_argument(
        "--fast",
        action="store_true",
        help="Force the fast tier for this run",
    )
    model_group.add_argument(
        "--deep",
        action="store_true",
        help="Force the advanced tier for this run",
    )
    parser.add_argument("--host", help="Override the Ollama host URL")
    parser.add_argument(
        "-c",
        "--conversation",
        type=int,
        help="Resume an existing conversation by id",
    )
    parser.add_argument("--list", action="store_true", help="List saved conversations")
    return parser


def _print_conversations(storage: Storage) -> None:
    conversations = storage.list_conversations()
    if not conversations:
        print("No conversations.")
        return
    for conversation in conversations:
        title = conversation.title or "(untitled)"
        print(f"{conversation.id}\t{conversation.updated_at}\t{title}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = Config.from_env()
    except ValueError as exc:
        print(f"broco: {exc}", file=sys.stderr)
        return 1

    if args.host:
        config = replace(config, ollama_host=args.host.rstrip("/"))

    tier_override: TierName | None = None
    if args.fast:
        tier_override = "fast"
    elif args.deep:
        tier_override = "advanced"
    model_override: str | None = args.model

    prompt = " ".join(args.prompt).strip()
    if not prompt and not args.list:
        parser.print_help()
        return 0

    wrote_output = False

    def emit(text: str) -> None:
        nonlocal wrote_output
        wrote_output = True
        sys.stdout.write(text)
        sys.stdout.flush()

    try:
        with Storage(config.db_path) as storage:
            if args.list:
                _print_conversations(storage)
                return 0
            agent = Agent(OllamaClient(config), storage, config)
            reply = agent.ask(
                prompt,
                conversation_id=args.conversation,
                tier_override=tier_override,
                model_override=model_override,
                on_text=emit,
            )
    except (ChatError, ConversationNotFoundError, StorageError, ValueError) as exc:
        if wrote_output:
            sys.stdout.write("\n")
            sys.stdout.flush()
        print(f"broco: {exc}", file=sys.stderr)
        return 1

    if reply.content and not reply.content.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()
    if args.conversation is None:
        print(f"broco: conversation {reply.conversation_id}", file=sys.stderr)
    return 0
