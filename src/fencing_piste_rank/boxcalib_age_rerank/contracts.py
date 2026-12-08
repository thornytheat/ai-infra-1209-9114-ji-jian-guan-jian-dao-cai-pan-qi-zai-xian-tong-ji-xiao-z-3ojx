"""Typed contracts for half-open calibration windows and age-weighted final piste slates."""

from __future__ import annotations

from dataclasses import dataclass, field


class BoxCalibError(ValueError):
    """Raised when calibration window timestamps or freshness parameters are invalid."""


@dataclass(frozen=True, slots=True)
class CalibrationWindow:
    piste_id: str
    scoring_box_id: str
    start_utc: str
    end_utc: str
    reason: str


@dataclass(frozen=True, slots=True)
class ExcludedPisteRecord:
    piste_id: str
    weapon: str
    scoring_box_id: str
    reason_code: str
    calib_start_utc: str
    calib_end_utc: str
    detail: str


@dataclass(frozen=True, slots=True)
class FinalPisteSlot:
    final_rank: int
    piste_id: str
    weapon: str
    hall_zone: str
    scoring_box_id: str
    base_adjusted_score: float
    freshness_factor: float
    hours_since_last_calib: float
    final_score: float
    ground_margin_ohm: float


@dataclass(frozen=True, slots=True)
class RerankSlateResult:
    squad_id: str
    eval_utc: str
    config_hash: str
    cache_hit: bool
    final_slots: tuple[FinalPisteSlot, ...]
    excluded_pistes: tuple[ExcludedPisteRecord, ...]
    weapon_counts: dict[str, int] = field(default_factory=dict)
    max_consecutive_weapon: int = 0
