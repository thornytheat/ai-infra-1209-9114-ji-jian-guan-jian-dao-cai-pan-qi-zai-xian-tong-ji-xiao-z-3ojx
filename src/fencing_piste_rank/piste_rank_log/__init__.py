"""Public facade for SHA-256 hash-chained ranking log, tamper detection, and atomic export."""

from __future__ import annotations

from .contracts import (
    GENESIS_PREV_HASH,
    ChainVerificationResult,
    ExportReceipt,
    RankLogEntry,
    RankLogError,
)
from .service import PisteRankLogService, compute_chain_entry_hash

__all__ = [
    "GENESIS_PREV_HASH",
    "ChainVerificationResult",
    "ExportReceipt",
    "PisteRankLogService",
    "RankLogEntry",
    "RankLogError",
    "compute_chain_entry_hash",
]
