"""Typed contracts for fencing squad context parsing and piste candidate preparation."""

from __future__ import annotations

from dataclasses import dataclass, field


ALLOWED_WEAPONS: tuple[str, ...] = ("foil", "epee", "sabre")
ALLOWED_TARGET_WEAPONS: tuple[str, ...] = ("foil", "epee", "sabre", "mixed")
ALLOWED_COACH_TIERS: tuple[str, ...] = ("club", "regional", "national", "fie_master")
ALLOWED_BOUT_FORMATS: tuple[str, ...] = ("pool_5", "de_15", "team_45")
ALLOWED_SURFACES: tuple[str, ...] = ("woven_inox", "aluminum_sectional", "copper_mesh")

WEAPON_ALIASES: dict[str, str] = {
    "foil": "foil",
    "floret": "foil",
    "fleuret": "foil",
    "花剑": "foil",
    "epee": "epee",
    "épée": "epee",
    "重剑": "epee",
    "sabre": "sabre",
    "saber": "sabre",
    "佩剑": "sabre",
    "mixed": "mixed",
    "混剑": "mixed",
}


class CtxPrepError(ValueError):
    """Raised when squad context metadata cannot be parsed into a valid request."""


@dataclass(frozen=True, slots=True)
class PisteCandidate:
    piste_id: str
    hall_zone: str
    weapon: str
    strip_surface: str
    strip_conductivity_ms: float
    ground_resistance_ohm: float
    ambient_humidity_pct: float
    bout_wait_minutes: float
    scoring_box_id: str
    last_calib_utc: str | None
    calib_start_utc: str | None
    calib_end_utc: str | None
    calib_reason: str
    base_affinity_logit: float


@dataclass(frozen=True, slots=True)
class SquadPrepRequest:
    squad_id: str
    coach_level: str
    target_weapon: str
    bout_format: str
    max_ground_ohm: float
    requested_count: int
    eval_utc: str
    weapon_quotas: dict[str, float]
    max_consecutive_weapon: int


@dataclass(frozen=True, slots=True)
class RejectedPisteRecord:
    piste_id: str
    reason_code: str
    detail: str


@dataclass(frozen=True, slots=True)
class PrepDiagnostics:
    total_raw_candidates: int
    accepted_count: int
    rejected_count: int
    alias_rewrites: dict[str, str] = field(default_factory=dict)
    status_code: str = "OK"


@dataclass(frozen=True, slots=True)
class PrepResult:
    request: SquadPrepRequest
    candidates: tuple[PisteCandidate, ...]
    rejected: tuple[RejectedPisteRecord, ...]
    diagnostics: PrepDiagnostics
