"""SQLite WAL policy vault with BEGIN IMMEDIATE optimistic locking and hash broadcasts."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from fencing_piste_rank.salle_wal_repo import SalleWalRepo

from .contracts import (
    InvalidationBroadcast,
    PolicyCacheSubscriber,
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyPublishCommand,
    PolicyRollbackCommand,
    PolicyValidationError,
    SallePolicyVersion,
)

REQUIRED_WEIGHT_KEYS: tuple[str, ...] = (
    "conductivity",
    "ground_margin",
    "humidity_comfort",
    "wait_urgency",
)
REQUIRED_WEAPON_KEYS: tuple[str, ...] = ("foil", "epee", "sabre")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_policy_hash(policy: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hash over sorted policy JSON."""
    encoded = json.dumps(dict(policy), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_policy_payload(raw_policy: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize salle reranking policy dictionary."""
    if not isinstance(raw_policy, Mapping):
        raise PolicyValidationError("Policy payload must be a mapping")

    policy_name = str(raw_policy.get("policy_name", "salle-policy")).strip()
    if not policy_name:
        raise PolicyValidationError("policy_name cannot be empty")

    weights_raw = raw_policy.get("weights")
    if not isinstance(weights_raw, Mapping):
        raise PolicyValidationError("weights mapping is required")
    weights: dict[str, float] = {}
    for key in REQUIRED_WEIGHT_KEYS:
        val = float(weights_raw.get(key, 0.0))
        if not math.isfinite(val) or val < 0.0:
            raise PolicyValidationError(f"Invalid weight {key}: {val!r}")
        weights[key] = val

    temperature = float(raw_policy.get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise PolicyValidationError(f"temperature must be > 0 and finite, got {temperature!r}")

    quotas_raw = raw_policy.get("weapon_quotas")
    if not isinstance(quotas_raw, Mapping):
        raise PolicyValidationError("weapon_quotas mapping is required")
    quotas: dict[str, float] = {}
    for weapon in REQUIRED_WEAPON_KEYS:
        qval = float(quotas_raw.get(weapon, 0.0))
        if not math.isfinite(qval) or qval < 0.0:
            raise PolicyValidationError(f"Invalid quota {weapon}: {qval!r}")
        quotas[weapon] = qval
    if sum(quotas.values()) <= 0.0:
        raise PolicyValidationError("weapon_quotas sum must be strictly positive")

    max_streak = raw_policy.get("max_consecutive_weapon", 1)
    if isinstance(max_streak, bool) or not isinstance(max_streak, int) or max_streak < 1:
        raise PolicyValidationError(f"max_consecutive_weapon must be >= 1, got {max_streak!r}")

    diversity_penalty = float(raw_policy.get("diversity_penalty", 0.25))
    if not math.isfinite(diversity_penalty) or diversity_penalty < 0.0:
        raise PolicyValidationError(f"Invalid diversity_penalty: {diversity_penalty!r}")

    calib_grace_seconds = raw_policy.get("calib_grace_seconds", 0)
    if isinstance(calib_grace_seconds, bool) or not isinstance(calib_grace_seconds, int) or calib_grace_seconds < 0:
        raise PolicyValidationError(f"calib_grace_seconds must be >= 0, got {calib_grace_seconds!r}")

    half_life = float(raw_policy.get("freshness_half_life_hours", 12.0))
    if not math.isfinite(half_life) or half_life <= 0.0:
        raise PolicyValidationError(f"freshness_half_life_hours must be > 0, got {half_life!r}")

    max_ground_ohm = float(raw_policy.get("max_ground_ohm", 5.0))
    if not math.isfinite(max_ground_ohm) or max_ground_ohm <= 0.0:
        raise PolicyValidationError(f"max_ground_ohm must be > 0, got {max_ground_ohm!r}")

    normalized: dict[str, Any] = {
        "policy_name": policy_name,
        "weights": weights,
        "temperature": temperature,
        "weapon_quotas": quotas,
        "max_consecutive_weapon": max_streak,
        "diversity_penalty": diversity_penalty,
        "calib_grace_seconds": calib_grace_seconds,
        "freshness_half_life_hours": half_life,
        "max_ground_ohm": max_ground_ohm,
    }
    if "reference_moments" in raw_policy and isinstance(raw_policy["reference_moments"], Mapping):
        normalized["reference_moments"] = dict(raw_policy["reference_moments"])
    return normalized


class SallePolicyVaultService:
    """Manages versioned salle policies in SQLite WAL and broadcasts config_hash changes."""

    def __init__(
        self,
        repo: SalleWalRepo,
        initial_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self._repo = repo
        self._subscribers: dict[str, PolicyCacheSubscriber | Callable[[str, str], int]] = {}
        self._ensure_seeded(initial_policy)

    def _ensure_seeded(self, initial_policy: Mapping[str, Any] | None) -> None:
        head = self._repo.read_one(
            "SELECT active_version, active_hash FROM salle_policy_head WHERE singleton_id = 1;"
        )
        if head is not None:
            return
        seed = validate_policy_payload(
            initial_policy
            if initial_policy is not None
            else {
                "policy_name": "salle-default-competition-v1",
                "weights": {
                    "conductivity": 0.34,
                    "ground_margin": 0.28,
                    "humidity_comfort": 0.16,
                    "wait_urgency": 0.22,
                },
                "temperature": 1.0,
                "weapon_quotas": {"foil": 0.4, "epee": 0.35, "sabre": 0.25},
                "max_consecutive_weapon": 1,
                "diversity_penalty": 0.25,
                "calib_grace_seconds": 0,
                "freshness_half_life_hours": 12.0,
                "max_ground_ohm": 5.0,
            }
        )
        cfg_hash = compute_policy_hash(seed)
        now = _utc_now_iso()
        policy_json = json.dumps(seed, sort_keys=True, separators=(",", ":"))
        with self._repo.immediate_tx() as cur:
            again = cur.execute(
                "SELECT active_version FROM salle_policy_head WHERE singleton_id = 1;"
            ).fetchone()
            if again is not None:
                return
            cur.execute(
                """
                INSERT INTO salle_policy_revisions
                    (version, config_hash, policy_json, author, note, created_utc, source_version)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (1, cfg_hash, policy_json, "system-bootstrap", "initial_seed", now, None),
            )
            cur.execute(
                """
                INSERT INTO salle_policy_head (singleton_id, active_version, active_hash, updated_utc)
                VALUES (1, ?, ?, ?);
                """,
                (1, cfg_hash, now),
            )

    def register_subscriber(
        self,
        module_name: str,
        subscriber: PolicyCacheSubscriber | Callable[[str, str], int],
    ) -> None:
        """Register a downstream cache holder to receive config_hash invalidations."""
        self._subscribers[module_name] = subscriber
        active = self.get_active_policy()
        self._notify_subscriber(subscriber, active.config_hash, "subscriber_attached")

    def _notify_subscriber(
        self,
        subscriber: PolicyCacheSubscriber | Callable[[str, str], int],
        new_hash: str,
        reason: str,
    ) -> int:
        if hasattr(subscriber, "invalidate_for_policy"):
            return int(subscriber.invalidate_for_policy(new_hash, reason=reason))
        return int(subscriber(new_hash, reason))

    def _broadcast_invalidation(
        self,
        version: int,
        previous_hash: str,
        new_hash: str,
        action: str,
        emitted_utc: str,
    ) -> InvalidationBroadcast:
        evicted: dict[str, int] = {}
        for name, sub in sorted(self._subscribers.items()):
            evicted[name] = self._notify_subscriber(sub, new_hash, f"{action}:v{version}")
        with self._repo.immediate_tx() as cur:
            cur.execute(
                """
                INSERT INTO salle_invalidation_events
                    (version, previous_hash, new_hash, action, subscribers_json, emitted_utc)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    version,
                    previous_hash,
                    new_hash,
                    action,
                    json.dumps(evicted, sort_keys=True),
                    emitted_utc,
                ),
            )
        return InvalidationBroadcast(
            version=version,
            previous_hash=previous_hash,
            new_config_hash=new_hash,
            action=action,
            emitted_utc=emitted_utc,
            evicted_counts=evicted,
        )

    def get_active_policy(self) -> SallePolicyVersion:
        row = self._repo.read_one(
            """
            SELECT r.version, r.config_hash, r.policy_json, r.author, r.note, r.created_utc, r.source_version
            FROM salle_policy_head h
            JOIN salle_policy_revisions r ON r.version = h.active_version
            WHERE h.singleton_id = 1;
            """
        )
        if row is None:
            raise PolicyNotFoundError("Active policy head not initialized")
        return SallePolicyVersion(
            version=int(row["version"]),
            config_hash=str(row["config_hash"]),
            policy=json.loads(str(row["policy_json"])),
            author=str(row["author"]),
            note=str(row["note"]),
            created_utc=str(row["created_utc"]),
            source_version=row["source_version"],
        )

    def list_versions(self) -> list[SallePolicyVersion]:
        rows = self._repo.read_all(
            """
            SELECT version, config_hash, policy_json, author, note, created_utc, source_version
            FROM salle_policy_revisions
            ORDER BY version ASC;
            """
        )
        return [
            SallePolicyVersion(
                version=int(r["version"]),
                config_hash=str(r["config_hash"]),
                policy=json.loads(str(r["policy_json"])),
                author=str(r["author"]),
                note=str(r["note"]),
                created_utc=str(r["created_utc"]),
                source_version=r["source_version"],
            )
            for r in rows
        ]

    def list_invalidation_events(self) -> list[dict[str, Any]]:
        rows = self._repo.read_all(
            """
            SELECT event_id, version, previous_hash, new_hash, action, subscribers_json, emitted_utc
            FROM salle_invalidation_events
            ORDER BY event_id ASC;
            """
        )
        return [
            {
                "event_id": int(r["event_id"]),
                "version": int(r["version"]),
                "previous_hash": str(r["previous_hash"]),
                "new_config_hash": str(r["new_hash"]),
                "action": str(r["action"]),
                "evicted_counts": json.loads(str(r["subscribers_json"])),
                "emitted_utc": str(r["emitted_utc"]),
            }
            for r in rows
        ]

    def publish_policy(
        self, command: PolicyPublishCommand
    ) -> tuple[SallePolicyVersion, InvalidationBroadcast]:
        """Publish a new policy revision guarded by BEGIN IMMEDIATE optimistic lock."""
        validated = validate_policy_payload(command.policy)
        new_hash = compute_policy_hash(validated)
        policy_json = json.dumps(validated, sort_keys=True, separators=(",", ":"))
        now = _utc_now_iso()

        with self._repo.immediate_tx() as cur:
            head = cur.execute(
                "SELECT active_version, active_hash FROM salle_policy_head WHERE singleton_id = 1;"
            ).fetchone()
            if head is None:
                raise PolicyNotFoundError("Policy head missing")
            current_ver = int(head["active_version"])
            previous_hash = str(head["active_hash"])
            if current_ver != command.expected_version:
                raise PolicyConflictError(
                    f"STALE_POLICY_VERSION: expected={command.expected_version}, active={current_ver}"
                )
            max_row = cur.execute("SELECT COALESCE(MAX(version), 0) AS mx FROM salle_policy_revisions;").fetchone()
            next_ver = int(max_row["mx"]) + 1
            cur.execute(
                """
                INSERT INTO salle_policy_revisions
                    (version, config_hash, policy_json, author, note, created_utc, source_version)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (next_ver, new_hash, policy_json, command.author, command.note, now, current_ver),
            )
            cur.execute(
                """
                UPDATE salle_policy_head
                SET active_version = ?, active_hash = ?, updated_utc = ?
                WHERE singleton_id = 1 AND active_version = ?;
                """,
                (next_ver, new_hash, now, command.expected_version),
            )
            if cur.rowcount != 1:
                raise PolicyConflictError(
                    f"STALE_POLICY_VERSION: concurrent update raced expected={command.expected_version}"
                )

        published = SallePolicyVersion(
            version=next_ver,
            config_hash=new_hash,
            policy=validated,
            author=command.author,
            note=command.note,
            created_utc=now,
            source_version=current_ver,
        )
        broadcast = self._broadcast_invalidation(
            version=next_ver,
            previous_hash=previous_hash,
            new_hash=new_hash,
            action="publish",
            emitted_utc=now,
        )
        return published, broadcast

    def rollback_policy(
        self, command: PolicyRollbackCommand
    ) -> tuple[SallePolicyVersion, InvalidationBroadcast]:
        """Roll back to a prior version's payload as a new monotonic revision with optimistic lock."""
        now = _utc_now_iso()
        with self._repo.immediate_tx() as cur:
            head = cur.execute(
                "SELECT active_version, active_hash FROM salle_policy_head WHERE singleton_id = 1;"
            ).fetchone()
            if head is None:
                raise PolicyNotFoundError("Policy head missing")
            current_ver = int(head["active_version"])
            previous_hash = str(head["active_hash"])
            if current_ver != command.expected_version:
                raise PolicyConflictError(
                    f"STALE_POLICY_VERSION: expected={command.expected_version}, active={current_ver}"
                )
            target_row = cur.execute(
                "SELECT version, config_hash, policy_json FROM salle_policy_revisions WHERE version = ?;",
                (command.target_version,),
            ).fetchone()
            if target_row is None:
                raise PolicyNotFoundError(f"Target policy version {command.target_version} does not exist")

            max_row = cur.execute("SELECT COALESCE(MAX(version), 0) AS mx FROM salle_policy_revisions;").fetchone()
            next_ver = int(max_row["mx"]) + 1
            target_json = str(target_row["policy_json"])
            target_hash = str(target_row["config_hash"])
            cur.execute(
                """
                INSERT INTO salle_policy_revisions
                    (version, config_hash, policy_json, author, note, created_utc, source_version)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    next_ver,
                    target_hash,
                    target_json,
                    command.author,
                    f"{command.note} (from v{command.target_version})",
                    now,
                    command.target_version,
                ),
            )
            cur.execute(
                """
                UPDATE salle_policy_head
                SET active_version = ?, active_hash = ?, updated_utc = ?
                WHERE singleton_id = 1 AND active_version = ?;
                """,
                (next_ver, target_hash, now, command.expected_version),
            )
            if cur.rowcount != 1:
                raise PolicyConflictError(
                    f"STALE_POLICY_VERSION: concurrent rollback raced expected={command.expected_version}"
                )

        rolled = SallePolicyVersion(
            version=next_ver,
            config_hash=target_hash,
            policy=json.loads(target_json),
            author=command.author,
            note=f"{command.note} (from v{command.target_version})",
            created_utc=now,
            source_version=command.target_version,
        )
        broadcast = self._broadcast_invalidation(
            version=next_ver,
            previous_hash=previous_hash,
            new_hash=target_hash,
            action="rollback",
            emitted_utc=now,
        )
        return rolled, broadcast
