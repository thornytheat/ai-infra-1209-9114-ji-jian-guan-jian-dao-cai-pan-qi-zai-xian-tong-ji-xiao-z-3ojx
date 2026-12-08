"""SQLite WAL repository for salle policy versions, invalidation broadcasts, and rank logs."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


class SalleRepoConflictError(RuntimeError):
    """Raised when optimistic locking detects a stale expected_version."""


class SalleRepoStorageError(RuntimeError):
    """Raised on unrecoverable repository payload or query errors."""


@dataclass(frozen=True, slots=True)
class RepoHealthStatus:
    db_path: str
    fallback_mode: bool
    fallback_reason: str
    wal_enabled: bool


class SalleWalRepo:
    """Thread-safe SQLite WAL repository with unwritable-path memory fallback."""

    def __init__(self, db_path: str | Path) -> None:
        self._requested_path = str(db_path)
        self._lock = threading.RLock()
        self._fallback_mode = False
        self._fallback_reason = ""
        self._wal_enabled = False
        self._conn = self._open_connection(Path(db_path))
        self._init_schema()

    @property
    def fallback_mode(self) -> bool:
        return self._fallback_mode

    @property
    def fallback_reason(self) -> str:
        return self._fallback_reason

    @property
    def wal_enabled(self) -> bool:
        return self._wal_enabled

    def health_status(self) -> RepoHealthStatus:
        return RepoHealthStatus(
            db_path=":memory:" if self._fallback_mode else self._requested_path,
            fallback_mode=self._fallback_mode,
            fallback_reason=self._fallback_reason,
            wal_enabled=self._wal_enabled,
        )

    def _open_connection(self, target: Path) -> sqlite3.Connection:
        if str(target) == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn
        try:
            parent = target.parent
            if parent.exists() and not parent.is_dir():
                raise OSError(f"Parent path is not a directory: {parent}")
            parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.is_dir():
                raise OSError(f"Database target is a directory: {target}")
            conn = sqlite3.connect(str(target), check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            if mode_row is not None and str(mode_row[0]).lower() == "wal":
                self._wal_enabled = True
            return conn
        except (OSError, sqlite3.Error) as exc:
            self._fallback_mode = True
            self._fallback_reason = f"{type(exc).__name__}: {exc}"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        with self.immediate_tx() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS salle_policy_head (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    active_version INTEGER NOT NULL,
                    active_hash TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS salle_policy_revisions (
                    version INTEGER PRIMARY KEY,
                    config_hash TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    author TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    source_version INTEGER
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS salle_invalidation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    previous_hash TEXT NOT NULL,
                    new_hash TEXT NOT NULL,
                    action TEXT NOT NULL,
                    subscribers_json TEXT NOT NULL,
                    emitted_utc TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS piste_rank_audit_chain (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    squad_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL
                );
                """
            )

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                yield cur
            except Exception:
                cur.execute("ROLLBACK;")
                raise
            else:
                cur.execute("COMMIT;")

    def read_one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def read_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def tamper_log_payload_for_audit(self, seq_id: int, altered_payload: dict[str, Any]) -> None:
        """Mutate raw payload_json directly in SQLite to simulate storage tampering."""
        encoded = json.dumps(altered_payload, sort_keys=True, separators=(",", ":"))
        with self.immediate_tx() as cur:
            cur.execute(
                "UPDATE piste_rank_audit_chain SET payload_json = ? WHERE seq_id = ?;",
                (encoded, seq_id),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
