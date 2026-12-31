"""SQLite persistence for conversations, messages, routing and tool calls."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from broco.config import TIER_NAMES, TierName

SCHEMA_VERSION = 1

_SCHEMA_V1 = """
CREATE TABLE conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL
        REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    thinking TEXT,
    model TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX idx_messages_conversation_id ON messages(conversation_id);

CREATE TABLE routing_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL
        REFERENCES messages(id) ON DELETE CASCADE,
    tier TEXT NOT NULL,
    model TEXT NOT NULL,
    rule TEXT NOT NULL,
    reason TEXT NOT NULL,
    is_override INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER,
    load_ms INTEGER,
    prompt_tokens INTEGER,
    eval_tokens INTEGER,
    created_at TEXT NOT NULL
);

CREATE INDEX idx_routing_decisions_message_id ON routing_decisions(message_id);

CREATE TABLE tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL
        REFERENCES messages(id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    result_json TEXT,
    status TEXT NOT NULL,
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX idx_tool_calls_message_id ON tool_calls(message_id);
"""


class StorageError(RuntimeError):
    """Raised when the SQLite store cannot be opened or written."""


class ConversationNotFoundError(StorageError):
    """Raised when a conversation id does not exist."""


@dataclass(frozen=True)
class Conversation:
    id: int
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredMessage:
    id: int
    conversation_id: int
    role: str
    content: str
    thinking: str | None
    model: str | None
    created_at: str


@dataclass(frozen=True)
class RoutingDecisionRecord:
    id: int
    message_id: int
    tier: str
    model: str
    rule: str
    reason: str
    is_override: bool
    duration_ms: int | None
    load_ms: int | None
    prompt_tokens: int | None
    eval_tokens: int | None
    created_at: str


@dataclass(frozen=True)
class ToolCallRecord:
    id: int
    message_id: int
    tool_name: str
    arguments: dict[str, Any]
    result: Any
    status: str
    error: str | None
    started_at: str
    finished_at: str | None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _lastrowid(cursor: sqlite3.Cursor) -> int:
    if cursor.lastrowid is None:
        raise StorageError("database insert did not return a row id")
    return int(cursor.lastrowid)


class Storage:
    """Thin wrapper around a SQLite database file."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(self.path)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._migrate()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot open database {self.path}: {exc}") from exc

    def _migrate(self) -> None:
        row = self._conn.execute("PRAGMA user_version").fetchone()
        version = int(row[0]) if row is not None else 0
        if version > SCHEMA_VERSION:
            raise StorageError(
                f"database schema version {version} is newer than supported {SCHEMA_VERSION}"
            )
        if version < 1:
            self._conn.executescript(_SCHEMA_V1)
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def create_conversation(self, title: str = "") -> int:
        now = _now()
        try:
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO conversations (title, created_at, updated_at) "
                    "VALUES (?, ?, ?)",
                    (title, now, now),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"cannot create conversation: {exc}") from exc
        return _lastrowid(cursor)

    def get_conversation(self, conversation_id: int) -> Conversation | None:
        try:
            row = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot read conversation: {exc}") from exc
        if row is None:
            return None
        return Conversation(
            id=int(row["id"]),
            title=str(row["title"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def list_conversations(self) -> list[Conversation]:
        try:
            rows = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot list conversations: {exc}") from exc
        return [
            Conversation(
                id=int(row["id"]),
                title=str(row["title"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        *,
        model: str | None = None,
        thinking: str | None = None,
    ) -> int:
        now = _now()
        try:
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO messages "
                    "(conversation_id, role, content, thinking, model, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (conversation_id, role, content, thinking, model, now),
                )
                self._conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
        except sqlite3.IntegrityError as exc:
            raise ConversationNotFoundError(
                f"conversation {conversation_id} not found"
            ) from exc
        except sqlite3.Error as exc:
            raise StorageError(f"cannot add message: {exc}") from exc
        return _lastrowid(cursor)

    def get_messages(self, conversation_id: int) -> list[StoredMessage]:
        try:
            rows = self._conn.execute(
                "SELECT id, conversation_id, role, content, thinking, model, created_at "
                "FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot read messages: {exc}") from exc
        return [
            StoredMessage(
                id=int(row["id"]),
                conversation_id=int(row["conversation_id"]),
                role=str(row["role"]),
                content=str(row["content"]),
                thinking=str(row["thinking"]) if row["thinking"] is not None else None,
                model=str(row["model"]) if row["model"] is not None else None,
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def add_routing_decision(
        self,
        message_id: int,
        tier: str,
        model: str,
        rule: str,
        reason: str,
        *,
        is_override: bool = False,
        duration_ms: int | None = None,
        load_ms: int | None = None,
        prompt_tokens: int | None = None,
        eval_tokens: int | None = None,
    ) -> int:
        now = _now()
        try:
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO routing_decisions "
                    "(message_id, tier, model, rule, reason, is_override, duration_ms, "
                    "load_ms, prompt_tokens, eval_tokens, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        message_id,
                        tier,
                        model,
                        rule,
                        reason,
                        int(is_override),
                        duration_ms,
                        load_ms,
                        prompt_tokens,
                        eval_tokens,
                        now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"message {message_id} not found") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"cannot add routing decision: {exc}") from exc
        return _lastrowid(cursor)

    def get_routing_decisions(self, message_id: int) -> list[RoutingDecisionRecord]:
        try:
            rows = self._conn.execute(
                "SELECT id, message_id, tier, model, rule, reason, is_override, "
                "duration_ms, load_ms, prompt_tokens, eval_tokens, created_at "
                "FROM routing_decisions WHERE message_id = ? ORDER BY id ASC",
                (message_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot read routing decisions: {exc}") from exc
        return [
            RoutingDecisionRecord(
                id=int(row["id"]),
                message_id=int(row["message_id"]),
                tier=str(row["tier"]),
                model=str(row["model"]),
                rule=str(row["rule"]),
                reason=str(row["reason"]),
                is_override=bool(row["is_override"]),
                duration_ms=(
                    int(row["duration_ms"]) if row["duration_ms"] is not None else None
                ),
                load_ms=int(row["load_ms"]) if row["load_ms"] is not None else None,
                prompt_tokens=(
                    int(row["prompt_tokens"]) if row["prompt_tokens"] is not None else None
                ),
                eval_tokens=(
                    int(row["eval_tokens"]) if row["eval_tokens"] is not None else None
                ),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def get_conversation_tier(self, conversation_id: int) -> TierName | None:
        try:
            row = self._conn.execute(
                "SELECT rd.tier AS tier FROM routing_decisions rd "
                "JOIN messages m ON m.id = rd.message_id "
                "WHERE m.conversation_id = ? ORDER BY rd.id DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot read conversation tier: {exc}") from exc
        if row is None:
            return None
        value = str(row["tier"])
        if value in TIER_NAMES:
            return value
        return None

    def add_tool_call(
        self,
        message_id: int,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        result: Any = None,
        status: str = "ok",
        error: str | None = None,
        started_at: str,
        finished_at: str | None = None,
    ) -> int:
        arguments_json = json.dumps(arguments, ensure_ascii=False)
        result_json = (
            json.dumps(result, ensure_ascii=False) if result is not None else None
        )
        try:
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO tool_calls "
                    "(message_id, tool_name, arguments_json, result_json, status, error, "
                    "started_at, finished_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        message_id,
                        tool_name,
                        arguments_json,
                        result_json,
                        status,
                        error,
                        started_at,
                        finished_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"message {message_id} not found") from exc
        except sqlite3.Error as exc:
            raise StorageError(f"cannot add tool call: {exc}") from exc
        return _lastrowid(cursor)

    def get_tool_calls(self, message_id: int) -> list[ToolCallRecord]:
        try:
            rows = self._conn.execute(
                "SELECT id, message_id, tool_name, arguments_json, result_json, status, "
                "error, started_at, finished_at "
                "FROM tool_calls WHERE message_id = ? ORDER BY id ASC",
                (message_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot read tool calls: {exc}") from exc
        records: list[ToolCallRecord] = []
        for row in rows:
            try:
                arguments: Any = json.loads(str(row["arguments_json"]))
            except json.JSONDecodeError:
                arguments = {}
            result: Any = None
            if row["result_json"] is not None:
                try:
                    result = json.loads(str(row["result_json"]))
                except json.JSONDecodeError:
                    result = None
            records.append(
                ToolCallRecord(
                    id=int(row["id"]),
                    message_id=int(row["message_id"]),
                    tool_name=str(row["tool_name"]),
                    arguments=arguments if isinstance(arguments, dict) else {},
                    result=result,
                    status=str(row["status"]),
                    error=str(row["error"]) if row["error"] is not None else None,
                    started_at=str(row["started_at"]),
                    finished_at=(
                        str(row["finished_at"])
                        if row["finished_at"] is not None
                        else None
                    ),
                )
            )
        return records
