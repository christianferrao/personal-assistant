"""Conversation loop with routing, tools, persistence, and one-request-at-a-time access."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from broco.config import Config, TierConfig, TierName
from broco.llm import ChatClient, ChatMetrics, ChatResult, Message
from broco.mood import (
    CpuMoodProvider,
    Mood,
    MoodProvider,
    build_system_prompt,
)
from broco.queue import DEFAULT_REQUEST_QUEUE, RequestQueue
from broco.router import (
    Router,
    RoutingDecision,
    expected_tools,
    parse_prompt_command,
)
from broco.storage import ConversationNotFoundError, Storage
from broco.tools import ToolOutcome, ToolRegistry, build_default_registry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Broco, a local-first personal AI assistant. Be concise and helpful. "
    "Use the provided tools for current time/date, weather, and web searches. "
    "Never invent live data such as current weather, current time, or search results; "
    "if a tool fails or is unavailable, say so."
)

MAX_TOOL_ROUNDS = 5

LIVE_DATA_GUARD_MESSAGE = (
    "I can't retrieve live data right now because the required tool was not used. "
    "Please try again or check the tool configuration."
)

TOOL_UNAVAILABLE_MESSAGE = (
    "I can't retrieve live data in the {tier} tier because tools are only available "
    "on the main tier. Try again without a tier override."
)


def _conversation_title(prompt: str) -> str:
    return " ".join(prompt.split())[:60]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _add_optional(first: int | None, second: int | None) -> int | None:
    if first is None and second is None:
        return None
    return (first or 0) + (second or 0)


def _sum_metrics(first: ChatMetrics, second: ChatMetrics) -> ChatMetrics:
    return ChatMetrics(
        total_duration_ms=_add_optional(first.total_duration_ms, second.total_duration_ms),
        load_duration_ms=_add_optional(first.load_duration_ms, second.load_duration_ms),
        prompt_tokens=_add_optional(first.prompt_tokens, second.prompt_tokens),
        eval_tokens=_add_optional(first.eval_tokens, second.eval_tokens),
    )


def _normalize_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any], str | None]:
    function = call.get("function")
    if not isinstance(function, dict):
        return "unknown", {}, "malformed tool call: missing function"
    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        return "unknown", {}, "malformed tool call: missing function name"
    raw_arguments: Any = function.get("arguments", {})
    if raw_arguments is None:
        raw_arguments = {}
    if isinstance(raw_arguments, str):
        try:
            raw_arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return name, {}, f"invalid tool arguments for {name}: not valid JSON"
    if not isinstance(raw_arguments, dict):
        return name, {}, f"invalid tool arguments for {name}: expected a JSON object"
    arguments = {str(key): value for key, value in raw_arguments.items()}
    return name, arguments, None


@dataclass(frozen=True)
class ToolExecution:
    """One executed tool call and its result or error."""

    tool_name: str
    arguments: dict[str, Any]
    outcome: ToolOutcome
    started_at: str
    finished_at: str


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
    tool_calls: list[ToolExecution] = field(default_factory=list)
    mood: str | None = None


@dataclass
class Agent:
    """Runs one conversation turn, routes it, executes tools, and persists the result."""

    client: ChatClient
    storage: Storage
    config: Config
    tools: ToolRegistry | None = None
    system_prompt: str = SYSTEM_PROMPT
    request_queue: RequestQueue = DEFAULT_REQUEST_QUEUE
    mood_provider: MoodProvider = field(default_factory=CpuMoodProvider)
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
        mood: Mood | None = None
        system_prompt = self.system_prompt
        if self.config.mood_enabled:
            mood = self.mood_provider.sample()
            system_prompt = build_system_prompt(self.system_prompt, mood)
            logger.info("mood: %s", mood.name)
        messages: list[Message] = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": text},
        ]

        registry = (
            self.tools if self.tools is not None else build_default_registry(self.config)
        )
        required_tools = expected_tools(text)
        tools_enabled = decision.tier == "main" and bool(registry.names())

        emitted = False

        def emit(chunk: str) -> None:
            nonlocal emitted
            emitted = True
            if on_text is not None:
                on_text(chunk)

        executions: list[ToolExecution] = []
        metrics = ChatMetrics()

        if required_tools and not tools_enabled:
            result = ChatResult(
                content=TOOL_UNAVAILABLE_MESSAGE.format(tier=decision.tier),
                model=tier_config.model,
            )
        elif tools_enabled:
            with self.request_queue.slot():
                result, executions, metrics = self._run_tool_turn(
                    messages, tier_config, registry, required_tools, emit
                )
        else:
            with self.request_queue.slot():
                result = self.client.chat(messages, tier=tier_config, on_text=emit)
            metrics = result.metrics

        if not emitted and result.content and on_text is not None:
            on_text(result.content)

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
        for execution in executions:
            self.storage.add_tool_call(
                message_id,
                execution.tool_name,
                execution.arguments,
                result=execution.outcome.result,
                status=execution.outcome.status,
                error=execution.outcome.error,
                started_at=execution.started_at,
                finished_at=execution.finished_at,
            )
        self.storage.add_routing_decision(
            message_id,
            decision.tier,
            result.model,
            decision.rule,
            decision.reason,
            is_override=decision.is_override,
            duration_ms=metrics.total_duration_ms,
            load_ms=metrics.load_duration_ms,
            prompt_tokens=metrics.prompt_tokens,
            eval_tokens=metrics.eval_tokens,
        )
        return Reply(
            conversation_id=conversation_id,
            message_id=message_id,
            content=result.content,
            model=result.model,
            decision=decision,
            thinking=result.thinking,
            metrics=metrics,
            tool_calls=executions,
            mood=mood.name if mood is not None else None,
        )

    def _run_tool_turn(
        self,
        messages: list[Message],
        tier: TierConfig,
        registry: ToolRegistry,
        required_tools: set[str],
        on_text: Callable[[str], None] | None,
    ) -> tuple[ChatResult, list[ToolExecution], ChatMetrics]:
        schemas = registry.schemas()
        executions: list[ToolExecution] = []
        metrics = ChatMetrics()
        expected_satisfied = not required_tools
        stream_allowed = not required_tools
        retry_used = False
        result: ChatResult | None = None

        for _ in range(MAX_TOOL_ROUNDS):
            callback = on_text if stream_allowed else None
            result = self.client.chat(
                messages, tier=tier, tools=schemas, on_text=callback
            )
            metrics = _sum_metrics(metrics, result.metrics)
            if not result.tool_calls:
                if required_tools and not expected_satisfied:
                    if not retry_used:
                        retry_used = True
                        if result.content:
                            messages.append(
                                {"role": "assistant", "content": result.content}
                            )
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "This request needs live data. Use the available "
                                    "tool to retrieve it; do not invent or guess "
                                    "current information."
                                ),
                            }
                        )
                        continue
                    result = ChatResult(
                        content=LIVE_DATA_GUARD_MESSAGE,
                        model=result.model,
                        metrics=result.metrics,
                    )
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": result.content,
                    "tool_calls": result.tool_calls,
                }
            )
            for call in result.tool_calls:
                name, arguments, parse_error = _normalize_tool_call(call)
                started_at = _utc_now()
                if parse_error is not None:
                    outcome = ToolOutcome(
                        tool_name=name,
                        arguments=arguments,
                        error=parse_error,
                    )
                else:
                    outcome = registry.run(name, arguments)
                    if outcome.error is not None:
                        logger.warning(
                            "tool %s failed: %s (arguments=%s)",
                            outcome.tool_name,
                            outcome.error,
                            outcome.arguments,
                        )
                    else:
                        logger.info("tool %s succeeded", outcome.tool_name)
                finished_at = _utc_now()
                executions.append(
                    ToolExecution(
                        tool_name=outcome.tool_name,
                        arguments=outcome.arguments,
                        outcome=outcome,
                        started_at=started_at,
                        finished_at=finished_at,
                    )
                )
                if outcome.tool_name in required_tools:
                    expected_satisfied = True
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": outcome.tool_name,
                        "content": outcome.to_content(),
                    }
                )
            if expected_satisfied:
                stream_allowed = True
        else:
            result = self.client.chat(
                messages,
                tier=tier,
                tools=None,
                on_text=on_text if stream_allowed else None,
            )
            metrics = _sum_metrics(metrics, result.metrics)
            if required_tools and not expected_satisfied:
                result = ChatResult(
                    content=LIVE_DATA_GUARD_MESSAGE,
                    model=result.model,
                    metrics=result.metrics,
                )

        if result is None:
            raise RuntimeError("tool loop produced no result")
        return result, executions, metrics
