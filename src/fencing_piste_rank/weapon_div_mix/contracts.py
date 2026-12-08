"""Typed contracts for weapon quota allocation and sliding-window piste diversification."""

from __future__ import annotations

from dataclasses import dataclass, field

from fencing_piste_rank.bout_safety_ranker.contracts import ScoredPiste


CANONICAL_WEAPONS: tuple[str, ...] = ("foil", "epee", "sabre")


class WeaponMixError(ValueError):
    """Raised when quota weights, slot counts, or diversification parameters are invalid."""


@dataclass(frozen=True, slots=True)
class DiversityPolicy:
    requested_count: int
    weapon_quotas: dict[str, float]
    max_consecutive_weapon: int = 1
    window_size: int = 3
    diversity_penalty: float = 0.25


@dataclass(frozen=True, slots=True)
class QuotaAllocation:
    target_total: int
    ideal_shares: dict[str, float]
    remainders: dict[str, float]
    allocated_slots: dict[str, int]
    available_counts: dict[str, int]
    conservation_verified: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "target_total": self.target_total,
            "ideal_shares": dict(self.ideal_shares),
            "remainders": dict(self.remainders),
            "allocated_slots": dict(self.allocated_slots),
            "available_counts": dict(self.available_counts),
            "conservation_verified": self.conservation_verified,
        }


@dataclass(frozen=True, slots=True)
class MixedPisteEntry:
    mix_rank: int
    piste: ScoredPiste
    adjusted_score: float
    streak_penalty: float
    consecutive_run_length: int
    quota_bucket_used: str


@dataclass(frozen=True, slots=True)
class MixReport:
    allocation: QuotaAllocation
    entries: tuple[MixedPisteEntry, ...]
    max_observed_streak: int
    weapon_distribution: dict[str, int] = field(default_factory=dict)
    quota_shortfall_weapons: tuple[str, ...] = field(default_factory=tuple)
