"""Public facade for sliding-window weapon diversification and quota conservation."""

from __future__ import annotations

from .contracts import (
    CANONICAL_WEAPONS,
    DiversityPolicy,
    MixedPisteEntry,
    MixReport,
    QuotaAllocation,
    WeaponMixError,
)
from .service import WeaponDivMixService, allocate_largest_remainder

__all__ = [
    "CANONICAL_WEAPONS",
    "DiversityPolicy",
    "MixedPisteEntry",
    "MixReport",
    "QuotaAllocation",
    "WeaponDivMixService",
    "WeaponMixError",
    "allocate_largest_remainder",
]
