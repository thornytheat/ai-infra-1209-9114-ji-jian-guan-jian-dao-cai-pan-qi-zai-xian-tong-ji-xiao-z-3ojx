"""Public facade for half-open scoring-box calibration window exclusion and age rerank."""

from __future__ import annotations

from .contracts import (
    BoxCalibError,
    CalibrationWindow,
    ExcludedPisteRecord,
    FinalPisteSlot,
    RerankSlateResult,
)
from .service import BoxCalibAgeRerankService, is_within_half_open_window

__all__ = [
    "BoxCalibAgeRerankService",
    "BoxCalibError",
    "CalibrationWindow",
    "ExcludedPisteRecord",
    "FinalPisteSlot",
    "RerankSlateResult",
    "is_within_half_open_window",
]
