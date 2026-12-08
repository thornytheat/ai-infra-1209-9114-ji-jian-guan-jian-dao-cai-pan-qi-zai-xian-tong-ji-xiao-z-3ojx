"""Typed contracts for salle policy versioning, optimistic locks, and cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class PolicyConflictError(RuntimeError):
    """Raised when expected_version does not match the active policy version."""


class PolicyNotFoundError(KeyError):
    """Raised when a requested policy version does not exist in the vault."""


class PolicyValidationError(ValueError):
    """Raised when policy configuration values fail schema or numerical checks."""


class PolicyCacheSubscriber(Protocol):
    def invalidate_for_policy(self, new_config_hash: str, reason: str = "policy_update") -> int:
        ...


@dataclass(frozen=True, slots=True)
class SallePolicyVersion:
    version: int
    config_hash: str
    policy: dict[str, Any]
    author: str
    note: str
    created_utc: str
    source_version: int | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "policy_name": self.policy.get("policy_name", ""),
            "author": self.author,
            "note": self.note,
            "created_utc": self.created_utc,
            "source_version": self.source_version,
        }


@dataclass(frozen=True, slots=True)
class PolicyPublishCommand:
    expected_version: int
    policy: dict[str, Any]
    author: str = "salle-director"
    note: str = "policy_publish"


@dataclass(frozen=True, slots=True)
class PolicyRollbackCommand:
    expected_version: int
    target_version: int
    author: str = "salle-director"
    note: str = "policy_rollback"


@dataclass(frozen=True, slots=True)
class InvalidationBroadcast:
    version: int
    previous_hash: str
    new_config_hash: str
    action: str
    emitted_utc: str
    evicted_counts: dict[str, int] = field(default_factory=dict)
