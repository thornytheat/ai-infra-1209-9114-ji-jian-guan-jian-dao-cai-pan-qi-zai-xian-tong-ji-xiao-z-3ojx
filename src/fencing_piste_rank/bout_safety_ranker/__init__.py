"""Public facade for numerically stable safety scoring with batch invariance and config caching."""

from __future__ import annotations

from .contracts import (
    COACH_TIER_BONUS,
    CacheStats,
    SafetyRankerError,
    ScoreBatchOutcome,
    ScoredPiste,
    ScorerWeights,
)
from .service import (
    BoutSafetyRankerService,
    decimal_softmax_reference,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "COACH_TIER_BONUS",
    "BoutSafetyRankerService",
    "CacheStats",
    "SafetyRankerError",
    "ScoreBatchOutcome",
    "ScoredPiste",
    "ScorerWeights",
    "decimal_softmax_reference",
    "shifted_logsumexp",
    "shifted_softmax",
]
