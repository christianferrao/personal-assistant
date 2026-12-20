"""Conversation loop with routing, persistence, and one-request-at-a-time access."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from broco.config import Config, TierName
from broco.llm import ChatClient, ChatMetrics, Message
from broco.queue import DEFAULT_REQUEST_QUEUE, RequestQueue
from broco.router import Router, RoutingDecision, parse_prompt_command
from broco.storage import ConversationNotFoundError, Storage

SYSTEM_PROMPT = "You are Broco, a local-first personal AI assistant. Be concise and helpful."


def _conversation_title(prompt: str) -> str:
    return " ".join(prompt.split())[:60]


@dataclass(frozen=True)
class Reply:
    """Result of one conversation turn."""

    conversation_id: int
    message_id: int
    content: str
    model: str
    decision: RoutingDecision
    thinking: str | None = None
    metrics: ChatMetrics = field(default_factory=ChatMetrics)


@dataclass
class Agent:
    """Runs one conversation turn, routes it, and persists the result."""

    client: ChatClient
    storage: Storage
    config: Config
    system_prompt: str = SYSTEM_PROMPT
    request_queue: RequestQueue = DEFAULT_REQUEST_QUEUE
    router: Router = field(init=False)

    def __post_init__(self) -> None:
        self.router = Router(self.config)

    def ask(
        self,
        prompt: str,
        *,
        conversation_id: int | None = None,
        tier_override: TierName | None = None,
        model_override: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        command_tier, text = parse_prompt_command(prompt)
        if not text:
            raise ValueError("prompt must not be empty")
        if tier_override is None:
            tier_override = command_tier

        history: list[Message] = []
        conversation_tier: TierName | None = None
        if conversation_id is not None:
            if self.storage.get_conversation(conversation_id) is None:
                raise ConversationNotFoundError(f"conversation {conversation_id} not found")
            history = [
                {"role": message.role, "content": message.content}
                for message in self.storage.get_messages(conversation_id)
            ]
            conversation_tier = self.storage.get_conversation_tier(conversation_id)

        decision = self.router.route(
            text,
            conversation_tier=conversation_tier,
            tier_override=tier_override,
            model_override=model_override,
        )
        tier_config = replace(self.config.tier(decision.tier), model=decision.model)
        messages: list[Message] = [
            {"role": "system", "content": self.system_prompt},
            *history,
            {"role": "user", "content": text},
        ]
        with self.request_queue.slot():
            result = self.client.chat(messages, tier=tier_config, on_text=on_text)

        if conversation_id is None:
            conversation_id = self.storage.create_conversation(_conversation_title(text))
        self.storage.add_message(conversation_id, "user", text)
        message_id = self.storage.add_message(
            conversation_id,
            "assistant",
            result.content,
            model=result.model,
            thinking=result.thinking,
        )
        self.storage.add_routing_decision(
            message_id,
            decision.tier,
            result.model,
            decision.rule,
            decision.reason,
            is_override=decision.is_override,
            duration_ms=result.metrics.total_duration_ms,
            load_ms=result.metrics.load_duration_ms,
            prompt_tokens=result.metrics.prompt_tokens,
            eval_tokens=result.metrics.eval_tokens,
        )
        return Reply(
            conversation_id=conversation_id,
            message_id=message_id,
            content=result.content,
            model=result.model,
            decision=decision,
            thinking=result.thinking,
            metrics=result.metrics,
        )
