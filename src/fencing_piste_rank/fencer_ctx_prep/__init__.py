"""Public facade for club bout squad context preparation and candidate piste sanitization."""

from __future__ import annotations

from .contracts import (
    ALLOWED_BOUT_FORMATS,
    ALLOWED_COACH_TIERS,
    ALLOWED_WEAPONS,
    WEAPON_ALIASES,
    CtxPrepError,
    PisteCandidate,
    PrepDiagnostics,
    PrepResult,
    RejectedPisteRecord,
    SquadPrepRequest,
)
from .service import FencerCtxPrepService, normalize_weapon_label, parse_utc_timestamp

__all__ = [
    "ALLOWED_BOUT_FORMATS",
    "ALLOWED_COACH_TIERS",
    "ALLOWED_WEAPONS",
    "WEAPON_ALIASES",
    "CtxPrepError",
    "FencerCtxPrepService",
    "PisteCandidate",
    "PrepDiagnostics",
    "PrepResult",
    "RejectedPisteRecord",
    "SquadPrepRequest",
    "normalize_weapon_label",
    "parse_utc_timestamp",
]
