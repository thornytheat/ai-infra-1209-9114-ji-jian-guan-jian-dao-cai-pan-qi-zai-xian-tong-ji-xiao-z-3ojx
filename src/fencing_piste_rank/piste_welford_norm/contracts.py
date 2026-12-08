"""Typed contracts for single-pass Welford feature standardization on piste telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_NORM_EPS: float = 1e-12

PISTE_NUMERIC_FEATURES: tuple[str, ...] = (
    "strip_conductivity_ms",
    "ambient_humidity_pct",
    "bout_wait_minutes",
    "ground_resistance_ohm",
)


class WelfordNormError(ValueError):
    """Raised when feature extraction or Welford moment parameters are invalid."""


@dataclass(frozen=True, slots=True)
class NormFeatureSpec:
    feature_name: str
    direction: float = 1.0
    clip_z: float = 8.0
    eps: float = DEFAULT_NORM_EPS


@dataclass(frozen=True, slots=True)
class RunningMomentState:
    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_safe: float
    is_zero_variance: bool

    def to_dict(self) -> dict[str, float | int | bool | str]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std_safe": self.std_safe,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True, slots=True)
class NormalizedPisteVector:
    piste_id: str
    weapon: str
    raw_values: dict[str, float]
    z_scores: dict[str, float]
    zero_variance_flags: tuple[str, ...]
    clipped_features: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WelfordBatchReport:
    moments: dict[str, RunningMomentState]
    vectors: tuple[NormalizedPisteVector, ...]
    zero_variance_features: tuple[str, ...] = field(default_factory=tuple)
    moment_source: str = "fitted"
