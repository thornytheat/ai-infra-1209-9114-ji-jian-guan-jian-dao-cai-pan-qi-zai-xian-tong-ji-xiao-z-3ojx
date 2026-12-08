"""Safety scoring service with shifted LogSumExp/Softmax, batch invariance, and hash caching."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, getcontext
from typing import Mapping, Sequence

from fencing_piste_rank.fencer_ctx_prep.contracts import PisteCandidate, SquadPrepRequest
from fencing_piste_rank.piste_welford_norm.contracts import NormalizedPisteVector

from .contracts import (
    COACH_TIER_BONUS,
    CacheStats,
    SafetyRankerError,
    ScoreBatchOutcome,
    ScoredPiste,
    ScorerWeights,
)


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute numerically stable LogSumExp(logits / temperature) via max-shift."""
    if not logits:
        raise SafetyRankerError("logits sequence cannot be empty")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise SafetyRankerError(f"temperature must be positive and finite, got {temperature!r}")
    scaled = [float(x) / temperature for x in logits]
    if any(not math.isfinite(val) for val in scaled):
        raise SafetyRankerError("logits contain non-finite values")
    max_val = max(scaled)
    acc = 0.0
    for val in scaled:
        acc += math.exp(val - max_val)
    result = max_val + math.log(acc)
    if not math.isfinite(result):
        raise SafetyRankerError("shifted_logsumexp produced non-finite output")
    return result


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute numerically stable Softmax(logits / temperature) via max-shift."""
    if not logits:
        raise SafetyRankerError("logits sequence cannot be empty")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise SafetyRankerError(f"temperature must be positive and finite, got {temperature!r}")
    scaled = [float(x) / temperature for x in logits]
    if any(not math.isfinite(val) for val in scaled):
        raise SafetyRankerError("logits contain non-finite values")
    max_val = max(scaled)
    exps = [math.exp(val - max_val) for val in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        raise SafetyRankerError("shifted_softmax denominator became invalid")
    return tuple(val / denom for val in exps)


def decimal_softmax_reference(
    logits: Sequence[float], temperature: float = 1.0, precision: int = 50
) -> tuple[float, ...]:
    """Compute high-precision 50-digit Decimal softmax reference for numerical reconciliation."""
    if not logits:
        raise SafetyRankerError("logits sequence cannot be empty")
    if precision < 28:
        raise SafetyRankerError("precision must be >= 28 digits")
    ctx = getcontext()
    old_prec = ctx.prec
    ctx.prec = precision
    try:
        temp_dec = Decimal(str(temperature))
        scaled = [Decimal(str(x)) / temp_dec for x in logits]
        max_dec = max(scaled)
        exps = [(val - max_dec).exp() for val in scaled]
        total = sum(exps)
        return tuple(float(val / total) for val in exps)
    finally:
        ctx.prec = old_prec


def _canonical_request_digest(
    request: SquadPrepRequest,
    candidates: Sequence[PisteCandidate],
    vectors: Sequence[NormalizedPisteVector],
    weights: ScorerWeights,
) -> str:
    payload = {
        "squad_id": request.squad_id,
        "coach_level": request.coach_level,
        "target_weapon": request.target_weapon,
        "bout_format": request.bout_format,
        "max_ground_ohm": request.max_ground_ohm,
        "weights": {
            "conductivity": weights.conductivity,
            "ground_margin": weights.ground_margin,
            "humidity_comfort": weights.humidity_comfort,
            "wait_urgency": weights.wait_urgency,
            "temperature": weights.temperature,
        },
        "items": [
            {
                "piste_id": c.piste_id,
                "weapon": c.weapon,
                "base_affinity_logit": c.base_affinity_logit,
                "ground_resistance_ohm": c.ground_resistance_ohm,
                "z_scores": v.z_scores,
            }
            for c, v in zip(candidates, vectors)
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class BoutSafetyRankerService:
    """Scores candidate pistes with batch invariance and config-hash invalidated caching."""

    def __init__(self, active_config_hash: str = "init") -> None:
        self._active_config_hash = str(active_config_hash)
        self._cache: dict[tuple[str, str], ScoreBatchOutcome] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0
        self._invalidation_log: list[dict[str, str]] = []

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    def cache_stats(self) -> CacheStats:
        return CacheStats(
            active_config_hash=self._active_config_hash,
            hits=self._hits,
            misses=self._misses,
            invalidations=self._invalidations,
            entries_count=len(self._cache),
        )

    def invalidate_for_policy(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Evict all cached scores not matching new_config_hash and update active hash."""
        evicted = len(self._cache)
        self._cache.clear()
        self._active_config_hash = str(new_config_hash)
        self._invalidations += 1
        self._invalidation_log.append(
            {
                "new_config_hash": self._active_config_hash,
                "reason": reason,
                "evicted_entries": str(evicted),
            }
        )
        return evicted

    def _score_single_candidate(
        self,
        request: SquadPrepRequest,
        candidate: PisteCandidate,
        vector: NormalizedPisteVector,
        weights: ScorerWeights,
    ) -> ScoredPiste:
        """Compute strictly sample-independent score for one piste candidate."""
        z = vector.z_scores
        cond_term = weights.conductivity * z["strip_conductivity_ms"]
        ground_margin_ohm = max(0.0, request.max_ground_ohm - candidate.ground_resistance_ohm)
        ground_term = weights.ground_margin * (
            z["ground_resistance_ohm"] + math.log1p(ground_margin_ohm)
        )
        humidity_ideal_penalty = abs(candidate.ambient_humidity_pct - 50.0) / 25.0
        humidity_term = weights.humidity_comfort * (z["ambient_humidity_pct"] - humidity_ideal_penalty)
        wait_term = weights.wait_urgency * z["bout_wait_minutes"]

        weapon_match_bonus = 0.45 if (
            request.target_weapon == "mixed" or request.target_weapon == candidate.weapon
        ) else -0.35
        coach_bonus = COACH_TIER_BONUS.get(request.coach_level, 0.0)
        surface_bonus = 0.12 if candidate.strip_surface == "copper_mesh" else (
            0.08 if candidate.strip_surface == "woven_inox" else 0.02
        )

        # Multi-head logits computed strictly from this single candidate (batch-invariant)
        head_logits = (
            candidate.base_affinity_logit + cond_term,
            ground_term + coach_bonus,
            humidity_term + surface_bonus,
            wait_term + weapon_match_bonus,
        )
        head_probs = shifted_softmax(head_logits, temperature=weights.temperature)
        head_lse = shifted_logsumexp(head_logits, temperature=weights.temperature)

        # Attention-pooled scalar score invariant to sibling candidates or batch padding
        raw_logit = sum(p * l for p, l in zip(head_probs, head_logits))
        calibrated_score = math.tanh(raw_logit / 12.0) * 10.0 + 0.25 * head_probs[0] + 0.15 * head_probs[1]

        return ScoredPiste(
            piste_id=candidate.piste_id,
            weapon=candidate.weapon,
            hall_zone=candidate.hall_zone,
            scoring_box_id=candidate.scoring_box_id,
            raw_logit=raw_logit,
            head_logits=head_logits,
            head_probs=head_probs,
            head_logsumexp=head_lse,
            calibrated_score=calibrated_score,
            ground_margin_ohm=ground_margin_ohm,
            last_calib_utc=candidate.last_calib_utc,
            calib_start_utc=candidate.calib_start_utc,
            calib_end_utc=candidate.calib_end_utc,
            calib_reason=candidate.calib_reason,
            score_breakdown={
                "conductivity": cond_term,
                "ground_margin": ground_term,
                "humidity": humidity_term,
                "wait_urgency": wait_term,
                "weapon_match": weapon_match_bonus,
                "coach_bonus": coach_bonus,
                "surface_bonus": surface_bonus,
            },
        )

    def score_slate(
        self,
        request: SquadPrepRequest,
        candidates: Sequence[PisteCandidate],
        vectors: Sequence[NormalizedPisteVector],
        weights: ScorerWeights | None = None,
        config_hash: str | None = None,
    ) -> ScoreBatchOutcome:
        """Score a candidate slate independently per item and cache by config_hash."""
        if len(candidates) != len(vectors):
            raise SafetyRankerError("candidates and vectors length mismatch")
        active_weights = weights or ScorerWeights()
        effective_hash = str(config_hash or self._active_config_hash)
        if effective_hash != self._active_config_hash:
            self.invalidate_for_policy(effective_hash, reason="config_hash_drift_detected")

        vec_by_id = {vec.piste_id: vec for vec in vectors}
        ordered_pairs = []
        for cand in candidates:
            vec = vec_by_id.get(cand.piste_id)
            if vec is None:
                raise SafetyRankerError(f"Missing normalized vector for {cand.piste_id}")
            ordered_pairs.append((cand, vec))

        req_digest = _canonical_request_digest(
            request,
            [p[0] for p in ordered_pairs],
            [p[1] for p in ordered_pairs],
            active_weights,
        )
        cache_key = (effective_hash, req_digest)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._hits += 1
            return ScoreBatchOutcome(
                squad_id=cached.squad_id,
                config_hash=cached.config_hash,
                cache_hit=True,
                scored_pistes=cached.scored_pistes,
                slate_probabilities=cached.slate_probabilities,
                slate_logsumexp=cached.slate_logsumexp,
            )

        self._misses += 1
        scored = [
            self._score_single_candidate(request, cand, vec, active_weights)
            for cand, vec in ordered_pairs
        ]
        scored.sort(key=lambda item: (-item.calibrated_score, item.piste_id))

        if scored:
            raw_slate_logits = [item.raw_logit for item in scored]
            slate_probs = shifted_softmax(raw_slate_logits, temperature=active_weights.temperature)
            slate_lse = shifted_logsumexp(raw_slate_logits, temperature=active_weights.temperature)
        else:
            slate_probs = ()
            slate_lse = 0.0

        outcome = ScoreBatchOutcome(
            squad_id=request.squad_id,
            config_hash=effective_hash,
            cache_hit=False,
            scored_pistes=tuple(scored),
            slate_probabilities=slate_probs,
            slate_logsumexp=slate_lse,
        )
        self._cache[cache_key] = outcome
        return outcome

    def score_batch_requests(
        self,
        batch_items: Sequence[tuple[SquadPrepRequest, Sequence[PisteCandidate], Sequence[NormalizedPisteVector]]],
        weights: ScorerWeights | None = None,
        config_hash: str | None = None,
    ) -> list[ScoreBatchOutcome]:
        """Score multiple variable-length requests with strict batch invariance."""
        results: list[ScoreBatchOutcome] = []
        for req, cands, vecs in batch_items:
            results.append(
                self.score_slate(
                    request=req,
                    candidates=cands,
                    vectors=vecs,
                    weights=weights,
                    config_hash=config_hash,
                )
            )
        return results
