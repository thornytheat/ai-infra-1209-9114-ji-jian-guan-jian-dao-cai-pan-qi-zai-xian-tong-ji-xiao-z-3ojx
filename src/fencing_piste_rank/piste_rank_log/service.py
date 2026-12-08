"""Hash-chained piste ranking audit log with tamper detection and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fencing_piste_rank.boxcalib_age_rerank.contracts import RerankSlateResult
from fencing_piste_rank.salle_wal_repo import SalleWalRepo

from .contracts import (
    GENESIS_PREV_HASH,
    ChainVerificationResult,
    ExportReceipt,
    RankLogEntry,
    RankLogError,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_chain_entry_hash(
    request_id: str,
    squad_id: str,
    config_hash: str,
    payload_json: str,
    prev_hash: str,
    recorded_utc: str,
) -> str:
    """Compute SHA-256 link hash binding payload, policy config_hash, and predecessor hash."""
    canonical = json.dumps(
        {
            "request_id": request_id,
            "squad_id": squad_id,
            "config_hash": config_hash,
            "payload_json": payload_json,
            "prev_hash": prev_hash,
            "recorded_utc": recorded_utc,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class PisteRankLogService:
    """Persists hash-chained ranking receipts, checks tamper integrity, and writes atomic exports."""

    def __init__(self, repo: SalleWalRepo, active_config_hash: str = "init") -> None:
        self._repo = repo
        self._active_config_hash = str(active_config_hash)
        self._invalidated_hashes: list[str] = []
        self._snapshot_cache: dict[str, list[RankLogEntry]] = {}

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidated_hashes(self) -> tuple[str, ...]:
        return tuple(self._invalidated_hashes)

    def invalidate_for_policy(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Invalidate cached log read snapshots when policy config_hash transitions."""
        del reason
        evicted = len(self._snapshot_cache)
        self._snapshot_cache.clear()
        if self._active_config_hash != str(new_config_hash):
            self._invalidated_hashes.append(self._active_config_hash)
            self._active_config_hash = str(new_config_hash)
        return evicted

    def append_rerank_result(
        self,
        request_id: str,
        result: RerankSlateResult,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> RankLogEntry:
        """Convert RerankSlateResult into canonical payload and append to SHA-256 chain."""
        payload: dict[str, Any] = {
            "eval_utc": result.eval_utc,
            "final_slots": [
                {
                    "final_rank": slot.final_rank,
                    "piste_id": slot.piste_id,
                    "weapon": slot.weapon,
                    "scoring_box_id": slot.scoring_box_id,
                    "final_score": round(slot.final_score, 8),
                }
                for slot in result.final_slots
            ],
            "excluded_pistes": [
                {
                    "piste_id": exc.piste_id,
                    "reason_code": exc.reason_code,
                    "calib_start_utc": exc.calib_start_utc,
                    "calib_end_utc": exc.calib_end_utc,
                }
                for exc in result.excluded_pistes
            ],
            "weapon_counts": dict(result.weapon_counts),
            "max_consecutive_weapon": result.max_consecutive_weapon,
        }
        if extra_meta:
            payload["meta"] = dict(extra_meta)
        return self.append_entry(
            request_id=request_id,
            squad_id=result.squad_id,
            config_hash=result.config_hash,
            payload=payload,
        )

    def append_entry(
        self,
        request_id: str,
        squad_id: str,
        config_hash: str,
        payload: Mapping[str, Any],
    ) -> RankLogEntry:
        """Append a single tamper-evident ranking log entry inside BEGIN IMMEDIATE."""
        if not str(request_id).strip():
            raise RankLogError("request_id cannot be empty")
        if not str(squad_id).strip():
            raise RankLogError("squad_id cannot be empty")
        cfg_hash = str(config_hash)
        if cfg_hash != self._active_config_hash:
            self.invalidate_for_policy(cfg_hash, reason="append_observed_new_hash")

        payload_dict = dict(payload)
        payload_json = json.dumps(payload_dict, sort_keys=True, separators=(",", ":"))
        recorded_utc = _utc_now_iso()

        with self._repo.immediate_tx() as cur:
            last_row = cur.execute(
                "SELECT entry_hash FROM piste_rank_audit_chain ORDER BY seq_id DESC LIMIT 1;"
            ).fetchone()
            prev_hash = str(last_row["entry_hash"]) if last_row is not None else GENESIS_PREV_HASH
            entry_hash = compute_chain_entry_hash(
                request_id=request_id,
                squad_id=squad_id,
                config_hash=cfg_hash,
                payload_json=payload_json,
                prev_hash=prev_hash,
                recorded_utc=recorded_utc,
            )
            cur.execute(
                """
                INSERT INTO piste_rank_audit_chain
                    (request_id, squad_id, config_hash, payload_json, prev_hash, entry_hash, recorded_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (request_id, squad_id, cfg_hash, payload_json, prev_hash, entry_hash, recorded_utc),
            )
            seq_id = int(cur.lastrowid)

        self._snapshot_cache.pop(self._active_config_hash, None)
        return RankLogEntry(
            seq_id=seq_id,
            request_id=request_id,
            squad_id=squad_id,
            config_hash=cfg_hash,
            payload=payload_dict,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            recorded_utc=recorded_utc,
        )

    def list_entries(self, config_hash: str | None = None) -> list[RankLogEntry]:
        """Return all log entries, optionally filtered to a specific config_hash."""
        cache_key = str(config_hash or "__ALL__")
        if cache_key in self._snapshot_cache and cache_key == self._active_config_hash:
            return list(self._snapshot_cache[cache_key])

        if config_hash is not None:
            rows = self._repo.read_all(
                """
                SELECT seq_id, request_id, squad_id, config_hash, payload_json, prev_hash, entry_hash, recorded_utc
                FROM piste_rank_audit_chain
                WHERE config_hash = ?
                ORDER BY seq_id ASC;
                """,
                (config_hash,),
            )
        else:
            rows = self._repo.read_all(
                """
                SELECT seq_id, request_id, squad_id, config_hash, payload_json, prev_hash, entry_hash, recorded_utc
                FROM piste_rank_audit_chain
                ORDER BY seq_id ASC;
                """
            )
        entries = [
            RankLogEntry(
                seq_id=int(r["seq_id"]),
                request_id=str(r["request_id"]),
                squad_id=str(r["squad_id"]),
                config_hash=str(r["config_hash"]),
                payload=json.loads(str(r["payload_json"])),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                recorded_utc=str(r["recorded_utc"]),
            )
            for r in rows
        ]
        if config_hash is not None and config_hash == self._active_config_hash:
            self._snapshot_cache[cache_key] = list(entries)
        return entries

    def verify_chain(self) -> ChainVerificationResult:
        """Recompute every SHA-256 hash link from genesis to head and report tampering."""
        rows = self._repo.read_all(
            """
            SELECT seq_id, request_id, squad_id, config_hash, payload_json, prev_hash, entry_hash, recorded_utc
            FROM piste_rank_audit_chain
            ORDER BY seq_id ASC;
            """
        )
        if not rows:
            return ChainVerificationResult(
                valid=True,
                total_entries=0,
                head_hash=GENESIS_PREV_HASH,
                tampered_seq_id=None,
                reason_code="EMPTY_CHAIN",
                detail="No log entries recorded yet",
            )

        expected_prev = GENESIS_PREV_HASH
        for row in rows:
            seq_id = int(row["seq_id"])
            stored_prev = str(row["prev_hash"])
            if stored_prev != expected_prev:
                return ChainVerificationResult(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_prev,
                    tampered_seq_id=seq_id,
                    reason_code="HASH_CHAIN_BROKEN_LINK",
                    detail=f"seq_id={seq_id} prev_hash mismatch",
                )
            recomputed = compute_chain_entry_hash(
                request_id=str(row["request_id"]),
                squad_id=str(row["squad_id"]),
                config_hash=str(row["config_hash"]),
                payload_json=str(row["payload_json"]),
                prev_hash=stored_prev,
                recorded_utc=str(row["recorded_utc"]),
            )
            stored_hash = str(row["entry_hash"])
            if recomputed != stored_hash:
                return ChainVerificationResult(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=stored_prev,
                    tampered_seq_id=seq_id,
                    reason_code="HASH_CHAIN_TAMPERED",
                    detail=f"seq_id={seq_id} entry_hash mismatch after payload or metadata edit",
                )
            expected_prev = stored_hash

        return ChainVerificationResult(
            valid=True,
            total_entries=len(rows),
            head_hash=expected_prev,
            tampered_seq_id=None,
            reason_code="OK",
            detail="All hash-chain links verified",
        )

    def export_atomic_json(self, dest_path: str | Path) -> ExportReceipt:
        """Verify chain integrity and write JSON export via temp file + fsync + os.replace."""
        verification = self.verify_chain()
        if not verification.valid:
            raise RankLogError(
                f"Refusing export on tampered chain at seq_id={verification.tampered_seq_id}: "
                f"{verification.reason_code}"
            )
        entries = self.list_entries()
        document = {
            "active_config_hash": self._active_config_hash,
            "invalidated_hashes": list(self._invalidated_hashes),
            "chain_head_hash": verification.head_hash,
            "entry_count": len(entries),
            "entries": [
                {
                    "seq_id": item.seq_id,
                    "request_id": item.request_id,
                    "squad_id": item.squad_id,
                    "config_hash": item.config_hash,
                    "prev_hash": item.prev_hash,
                    "entry_hash": item.entry_hash,
                    "recorded_utc": item.recorded_utc,
                    "payload": item.payload,
                }
                for item in entries
            ],
        }
        raw_bytes = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_name = tmp_fh.name
                tmp_fh.write(raw_bytes)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            os.replace(tmp_name, target)
            tmp_name = None
        finally:
            if tmp_name is not None and os.path.exists(tmp_name):
                os.unlink(tmp_name)

        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        return ExportReceipt(
            export_path=str(target),
            entry_count=len(entries),
            config_hash=self._active_config_hash,
            chain_head_hash=verification.head_hash,
            file_sha256=file_sha,
            bytes_written=len(raw_bytes),
            invalidated_hashes=tuple(self._invalidated_hashes),
        )
