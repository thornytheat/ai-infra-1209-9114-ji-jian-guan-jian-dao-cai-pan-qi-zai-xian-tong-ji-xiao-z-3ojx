"""Public facade for Welford online standardization of fencing piste features."""

from __future__ import annotations

from .contracts import (
    DEFAULT_NORM_EPS,
    PISTE_NUMERIC_FEATURES,
    NormalizedPisteVector,
    NormFeatureSpec,
    RunningMomentState,
    WelfordBatchReport,
    WelfordNormError,
)
from .service import PisteWelfordNormService, WelfordAccumulator

__all__ = [
    "DEFAULT_NORM_EPS",
    "PISTE_NUMERIC_FEATURES",
    "NormalizedPisteVector",
    "NormFeatureSpec",
    "PisteWelfordNormService",
    "RunningMomentState",
    "WelfordAccumulator",
    "WelfordBatchReport",
    "WelfordNormError",
]
