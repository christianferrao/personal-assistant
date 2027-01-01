"""FastAPI web interface and JSON API for Broco."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import secrets
import sys
import threading
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from queue import Queue
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from broco.agent import Agent
from broco.config import Config, TierName
from broco.llm import ChatError, OllamaClient
from broco.log import configure_logging
from broco.storage import (
    ConversationNotFoundError,
    Storage,
    StorageError,
)
from broco.voice.routes import create_voice_router
from broco.voice.stt import SpeechToText
from broco.voice.tts import TextToSpeech

configure_logging()

SESSION_COOKIE = "broco_session"
SESSION_MAX_AGE = 60 * 60 * 24 * 30
STATIC_DIR = Path(__file__).parent / "static"


class LoginRequest(BaseModel):
    token: str


class ChatRequest(BaseModel):
    prompt: str
    conversation_id: int | None = None
    tier: Literal["auto", "fast", "main", "advanced"] = "auto"
    model: str | None = None


def _session_value(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _is_authenticated(request: Request, config: Config) -> bool:
    token = config.web_token
    if token is None:
        return True
    expected = _session_value(token)
    cookie = request.cookies.get(SESSION_COOKIE)
    if cookie is not None and secrets.compare_digest(cookie, expected):
        return True
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        supplied = header[7:].strip()
        if secrets.compare_digest(supplied, token):
            return True
    return False


def _require_auth(request: Request) -> Config:
    config: Config = request.app.state.config
    if not _is_authenticated(request, config):
        raise HTTPException(status_code=401, detail="authentication required")
    return config


def is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_bind(host: str, token: str | None) -> None:
    if not is_loopback_host(host) and not token:
        raise ValueError(
            "BROCO_WEB_TOKEN must be set when binding the web interface to a "
            "non-loopback address"
        )


def _conversation_detail(storage: Storage, conversation_id: int) -> dict[str, Any]:
    conversation = storage.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    messages: list[dict[str, Any]] = []
    for message in storage.get_messages(conversation_id):
        tool_calls = [
            {
                "tool_name": call.tool_name,
                "status": call.status,
                "arguments": call.arguments,
                "result": call.result,
                "error": call.error,
            }
            for call in storage.get_tool_calls(message.id)
        ]
        decisions = storage.get_routing_decisions(message.id)
        routing: dict[str, Any] | None = None
        if decisions:
            last = decisions[-1]
            routing = {
                "tier": last.tier,
                "model": last.model,
                "rule": last.rule,
                "reason": last.reason,
                "is_override": last.is_override,
            }
        messages.append(
            {
                "id": message.id,
                "role": message.role,
                "content": message.content,
                "model": message.model,
                "created_at": message.created_at,
                "routing": routing,
                "tool_calls": tool_calls,
            }
        )
    return {
        "conversation": {
            "id": conversation.id,
            "title": conversation.title,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
        },
        "messages": messages,
    }


def create_app(
    config: Config | None = None,
    *,
    stt: SpeechToText | None = None,
    tts: TextToSpeech | None = None,
) -> FastAPI:
    """Create the FastAPI application for a given configuration."""
    app_config = config if config is not None else Config.from_env()
    app = FastAPI(title="Broco", docs_url=None, redoc_url=None)
    app.state.config = app_config
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(create_voice_router(app_config, _require_auth, stt=stt, tts=tts))

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health_alias() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/auth")
    def auth_status(request: Request) -> dict[str, bool]:
        cfg: Config = request.app.state.config
        return {
            "auth_required": cfg.web_token is not None,
            "authenticated": _is_authenticated(request, cfg),
        }

    @app.post("/api/login")
    def login(payload: LoginRequest, response: Response, request: Request) -> dict[str, bool]:
        cfg: Config = request.app.state.config
        if cfg.web_token is None:
            return {"ok": True}
        if not secrets.compare_digest(payload.token, cfg.web_token):
            raise HTTPException(status_code=401, detail="invalid token")
        response.set_cookie(
            key=SESSION_COOKIE,
            value=_session_value(cfg.web_token),
            httponly=True,
            samesite="lax",
            max_age=SESSION_MAX_AGE,
            path="/",
        )
        return {"ok": True}

    @app.post("/api/logout")
    def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/tiers")
    def tiers(request: Request) -> list[dict[str, Any]]:
        cfg = _require_auth(request)
        return [
            {
                "name": name,
                "model": cfg.tier(name).model,
                "enabled": cfg.tier(name).enabled,
                "num_ctx": cfg.tier(name).num_ctx,
            }
            for name in ("fast", "main", "advanced")
        ]

    @app.get("/api/conversations")
    def list_conversations(request: Request) -> list[dict[str, Any]]:
        cfg = _require_auth(request)
        with Storage(cfg.db_path) as storage:
            return [
                {
                    "id": item.id,
                    "title": item.title,
                    "created_at": item.created_at,
                    "updated_at": item.updated_at,
                }
                for item in storage.list_conversations()
            ]

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation(conversation_id: int, request: Request) -> dict[str, Any]:
        cfg = _require_auth(request)
        with Storage(cfg.db_path) as storage:
            return _conversation_detail(storage, conversation_id)

    @app.post("/api/chat")
    def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
        cfg = _require_auth(request)
        prompt = payload.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt must not be empty")
        if payload.conversation_id is not None:
            with Storage(cfg.db_path) as storage:
                if storage.get_conversation(payload.conversation_id) is None:
                    raise HTTPException(status_code=404, detail="conversation not found")

        tier_override: TierName | None = None
        if payload.tier != "auto":
            tier_override = payload.tier

        events: Queue[tuple[str, str] | None] = Queue()

        def worker() -> None:
            try:
                with Storage(cfg.db_path) as storage:
                    agent = Agent(OllamaClient(cfg), storage, cfg)
                    reply = agent.ask(
                        prompt,
                        conversation_id=payload.conversation_id,
                        tier_override=tier_override,
                        model_override=payload.model,
                        on_text=lambda chunk: events.put(
                            ("delta", json.dumps({"text": chunk}))
                        ),
                    )
                    done = {
                        "conversation_id": reply.conversation_id,
                        "message_id": reply.message_id,
                        "model": reply.model,
                        "tier": reply.decision.tier,
                        "rule": reply.decision.rule,
                        "reason": reply.decision.reason,
                        "mood": reply.mood,
                        "tool_calls": [
                            {
                                "tool_name": call.tool_name,
                                "status": call.outcome.status,
                            }
                            for call in reply.tool_calls
                        ],
                    }
                    events.put(("done", json.dumps(done)))
            except (
                ChatError,
                ConversationNotFoundError,
                StorageError,
                ValueError,
            ) as exc:
                events.put(("error", json.dumps({"error": str(exc)})))
            except Exception as exc:  # pragma: no cover - defensive stream guard
                events.put(
                    ("error", json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
                )
            finally:
                events.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        def event_stream() -> Iterator[str]:
            while True:
                item = events.get()
                if item is None:
                    break
                event, data = item
                yield f"event: {event}\ndata: {data}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="broco-web",
        description="Run the Broco web interface.",
    )
    parser.add_argument("--host", help="Bind address (overrides BROCO_WEB_HOST)")
    parser.add_argument("--port", type=int, help="Port (overrides BROCO_WEB_PORT)")
    args = parser.parse_args(argv)

    try:
        config = Config.from_env()
        if args.host or args.port:
            config = replace(
                config,
                web_host=args.host or config.web_host,
                web_port=args.port or config.web_port,
            )
        validate_bind(config.web_host, config.web_token)
    except ValueError as exc:
        print(f"broco-web: {exc}", file=sys.stderr)
        return 1

    print(f"Broco web UI on http://{config.web_host}:{config.web_port}")
    uvicorn.run(
        create_app(config),
        host=config.web_host,
        port=config.web_port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
