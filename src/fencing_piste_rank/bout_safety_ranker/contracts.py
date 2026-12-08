"""Typed contracts for safety-aware piste scoring, head calibration, and cache stats."""

from __future__ import annotations

from dataclasses import dataclass, field


COACH_TIER_BONUS: dict[str, float] = {
    "club": 0.0,
    "regional": 0.15,
    "national": 0.30,
    "fie_master": 0.45,
}


class SafetyRankerError(ValueError):
    """Raised when scoring weights, logits, or batch dimensions are invalid."""


@dataclass(frozen=True, slots=True)
class ScorerWeights:
    conductivity: float = 0.34
    ground_margin: float = 0.28
    humidity_comfort: float = 0.16
    wait_urgency: float = 0.22
    temperature: float = 1.0


@dataclass(frozen=True, slots=True)
class ScoredPiste:
    piste_id: str
    weapon: str
    hall_zone: str
    scoring_box_id: str
    raw_logit: float
    head_logits: tuple[float, ...]
    head_probs: tuple[float, ...]
    head_logsumexp: float
    calibrated_score: float
    ground_margin_ohm: float
    last_calib_utc: str | None
    calib_start_utc: str | None
    calib_end_utc: str | None
    calib_reason: str
    score_breakdown: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CacheStats:
    active_config_hash: str
    hits: int
    misses: int
    invalidations: int
    entries_count: int


@dataclass(frozen=True, slots=True)
class ScoreBatchOutcome:
    squad_id: str
    config_hash: str
    cache_hit: bool
    scored_pistes: tuple[ScoredPiste, ...]
    slate_probabilities: tuple[float, ...]
    slate_logsumexp: float
