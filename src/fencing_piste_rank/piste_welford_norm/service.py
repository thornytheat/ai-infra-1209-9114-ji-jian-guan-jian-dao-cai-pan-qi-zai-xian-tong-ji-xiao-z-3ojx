"""Single-pass Welford standardization service resistant to large offsets and zero variance."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from fencing_piste_rank.fencer_ctx_prep.contracts import PisteCandidate

from .contracts import (
    DEFAULT_NORM_EPS,
    PISTE_NUMERIC_FEATURES,
    NormalizedPisteVector,
    NormFeatureSpec,
    RunningMomentState,
    WelfordBatchReport,
    WelfordNormError,
)


class WelfordAccumulator:
    """Online Welford variance accumulator avoiding catastrophic cancellation."""

    def __init__(self, feature_name: str, eps: float = DEFAULT_NORM_EPS) -> None:
        if not math.isfinite(eps) or eps <= 0.0:
            raise WelfordNormError(f"eps must be positive and finite, got {eps!r}")
        self.feature_name = feature_name
        self.eps = float(eps)
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise WelfordNormError(f"Non-finite feature value for {self.feature_name}: {value!r}")
        self._count += 1
        delta = value - self._mean
        self._mean += delta / self._count
        delta2 = value - self._mean
        self._m2 += delta * delta2

    def update_many(self, values: Sequence[float]) -> None:
        for item in values:
            self.update(float(item))

    def snapshot(self) -> RunningMomentState:
        if self._count == 0:
            return RunningMomentState(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std_safe=math.sqrt(self.eps),
                is_zero_variance=True,
            )
        raw_var = self._m2 / self._count
        variance = 0.0 if raw_var < 0.0 else raw_var
        std_safe = math.sqrt(variance + self.eps)
        is_zero_var = variance <= 1e-18
        return RunningMomentState(
            feature_name=self.feature_name,
            count=self._count,
            mean=self._mean,
            m2=self._m2,
            variance=variance,
            std_safe=std_safe,
            is_zero_variance=is_zero_var,
        )


def _build_default_specs(eps: float) -> dict[str, NormFeatureSpec]:
    return {
        "strip_conductivity_ms": NormFeatureSpec("strip_conductivity_ms", direction=1.0, clip_z=8.0, eps=eps),
        "ambient_humidity_pct": NormFeatureSpec("ambient_humidity_pct", direction=-1.0, clip_z=8.0, eps=eps),
        "bout_wait_minutes": NormFeatureSpec("bout_wait_minutes", direction=1.0, clip_z=8.0, eps=eps),
        "ground_resistance_ohm": NormFeatureSpec("ground_resistance_ohm", direction=-1.0, clip_z=8.0, eps=eps),
    }


def _extract_feature_value(candidate: PisteCandidate | Mapping[str, Any], feature_name: str) -> float:
    if isinstance(candidate, PisteCandidate):
        raw = getattr(candidate, feature_name)
    elif isinstance(candidate, Mapping):
        if feature_name not in candidate:
            raise WelfordNormError(f"Missing feature {feature_name!r} on candidate mapping")
        raw = candidate[feature_name]
    else:
        raise WelfordNormError(f"Unsupported candidate type: {type(candidate).__name__}")
    val = float(raw)
    if not math.isfinite(val):
        raise WelfordNormError(f"Non-finite value for {feature_name}: {val!r}")
    return val


class PisteWelfordNormService:
    """Computes numerically stable Welford moments and normalizes piste candidate telemetry."""

    def __init__(
        self,
        eps: float = DEFAULT_NORM_EPS,
        specs: Mapping[str, NormFeatureSpec] | None = None,
    ) -> None:
        if not math.isfinite(eps) or eps <= 0.0:
            raise WelfordNormError(f"eps must be positive and finite, got {eps!r}")
        self._eps = float(eps)
        self._specs = dict(specs) if specs is not None else _build_default_specs(self._eps)
        for feat in PISTE_NUMERIC_FEATURES:
            if feat not in self._specs:
                raise WelfordNormError(f"Missing NormFeatureSpec for {feat}")

    def fit_moments(self, candidates: Sequence[PisteCandidate | Mapping[str, Any]]) -> dict[str, RunningMomentState]:
        """Run single-pass Welford accumulation over all numeric piste features."""
        accumulators = {
            feat: WelfordAccumulator(feat, eps=self._specs[feat].eps)
            for feat in PISTE_NUMERIC_FEATURES
        }
        for item in candidates:
            for feat in PISTE_NUMERIC_FEATURES:
                accumulators[feat].update(_extract_feature_value(item, feat))
        return {feat: acc.snapshot() for feat, acc in accumulators.items()}

    def moments_from_dict(self, raw_moments: Mapping[str, Mapping[str, Any]]) -> dict[str, RunningMomentState]:
        """Reconstruct immutable RunningMomentState dictionary from policy JSON config."""
        parsed: dict[str, RunningMomentState] = {}
        for feat in PISTE_NUMERIC_FEATURES:
            entry = raw_moments.get(feat)
            if not isinstance(entry, Mapping):
                raise WelfordNormError(f"Reference moments missing feature {feat!r}")
            mean = float(entry.get("mean", 0.0))
            variance = max(0.0, float(entry.get("variance", 0.0)))
            count = int(entry.get("count", 1))
            if not math.isfinite(mean) or not math.isfinite(variance) or count < 0:
                raise WelfordNormError(f"Invalid reference moments for {feat!r}: {entry}")
            eps = self._specs[feat].eps
            std_safe = math.sqrt(variance + eps)
            parsed[feat] = RunningMomentState(
                feature_name=feat,
                count=count,
                mean=mean,
                m2=variance * max(count, 1),
                variance=variance,
                std_safe=std_safe,
                is_zero_variance=variance <= 1e-18,
            )
        return parsed

    def transform_one(
        self,
        candidate: PisteCandidate | Mapping[str, Any],
        moments: Mapping[str, RunningMomentState],
    ) -> NormalizedPisteVector:
        """Standardize a single piste vector strictly using supplied moments."""
        if isinstance(candidate, PisteCandidate):
            piste_id = candidate.piste_id
            weapon = candidate.weapon
        else:
            piste_id = str(candidate.get("piste_id", "UNKNOWN"))
            weapon = str(candidate.get("weapon", "foil"))

        raw_values: dict[str, float] = {}
        z_scores: dict[str, float] = {}
        zero_var_flags: list[str] = []
        clipped_features: list[str] = []

        for feat in PISTE_NUMERIC_FEATURES:
            if feat not in moments:
                raise WelfordNormError(f"Missing moment state for feature {feat!r}")
            moment = moments[feat]
            spec = self._specs[feat]
            val = _extract_feature_value(candidate, feat)
            raw_values[feat] = val
            if moment.is_zero_variance:
                zero_var_flags.append(feat)
            denom = math.sqrt(max(0.0, moment.variance) + spec.eps)
            raw_z = ((val - moment.mean) / denom) * spec.direction
            if raw_z > spec.clip_z:
                clipped_features.append(feat)
                z_val = spec.clip_z
            elif raw_z < -spec.clip_z:
                clipped_features.append(feat)
                z_val = -spec.clip_z
            else:
                z_val = raw_z
            if not math.isfinite(z_val):
                raise WelfordNormError(f"Standardized z-score became non-finite for {piste_id}.{feat}")
            z_scores[feat] = z_val

        return NormalizedPisteVector(
            piste_id=piste_id,
            weapon=weapon,
            raw_values=raw_values,
            z_scores=z_scores,
            zero_variance_flags=tuple(zero_var_flags),
            clipped_features=tuple(clipped_features),
        )

    def normalize_batch(
        self,
        candidates: Sequence[PisteCandidate | Mapping[str, Any]],
        reference_moments: Mapping[str, RunningMomentState] | None = None,
    ) -> WelfordBatchReport:
        """Normalize a batch of piste candidates using frozen reference or Welford-fitted moments."""
        if reference_moments is not None:
            active_moments = dict(reference_moments)
            source = "reference"
        else:
            active_moments = self.fit_moments(candidates)
            source = "fitted"

        vectors = tuple(self.transform_one(item, active_moments) for item in candidates)
        zero_var_feats = tuple(
            feat for feat in PISTE_NUMERIC_FEATURES if active_moments[feat].is_zero_variance
        )
        return WelfordBatchReport(
            moments=active_moments,
            vectors=vectors,
            zero_variance_features=zero_var_feats,
            moment_source=source,
        )

    def summarize_moments(self, moments: Mapping[str, RunningMomentState]) -> dict[str, dict[str, Any]]:
        """Return JSON-serializable summary of fitted or reference moments."""
        return {feat: state.to_dict() for feat, state in moments.items()}
