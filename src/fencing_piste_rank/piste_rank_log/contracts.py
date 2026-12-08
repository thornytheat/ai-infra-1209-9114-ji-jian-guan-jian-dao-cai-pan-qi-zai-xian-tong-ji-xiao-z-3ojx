"""Typed contracts for hash-chained piste ranking logs and atomic JSON exports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


GENESIS_PREV_HASH: str = "0" * 64
LOG_CHAIN_VERSION: str = "sha256-v1"
VALID_CHAIN_STATUS_CODES: tuple[str, ...] = (
    "OK",
    "EMPTY_CHAIN",
    "HASH_CHAIN_BROKEN_LINK",
    "HASH_CHAIN_TAMPERED",
)


class RankLogError(RuntimeError):
    """Raised when ranking log verification, append, or atomic export fails."""


@dataclass(frozen=True, slots=True)
class RankLogEntry:
    seq_id: int
    request_id: str
    squad_id: str
    config_hash: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    recorded_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "request_id": self.request_id,
            "squad_id": self.squad_id,
            "config_hash": self.config_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "recorded_utc": self.recorded_utc,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True, slots=True)
class ChainVerificationResult:
    valid: bool
    total_entries: int
    head_hash: str
    tampered_seq_id: int | None = None
    reason_code: str = "OK"
    detail: str = "Hash chain verified"


@dataclass(frozen=True, slots=True)
class ExportReceipt:
    export_path: str
    entry_count: int
    config_hash: str
    chain_head_hash: str
    file_sha256: str
    bytes_written: int
    invalidated_hashes: tuple[str, ...] = field(default_factory=tuple)
