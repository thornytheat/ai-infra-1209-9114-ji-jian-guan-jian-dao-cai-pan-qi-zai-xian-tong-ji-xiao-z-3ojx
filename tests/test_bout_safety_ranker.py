"""Unit tests for bout_safety_ranker shifted LogSumExp/Softmax, batch invariance, and caching."""

from __future__ import annotations

import math
import unittest

from fencing_piste_rank.bout_safety_ranker import (
    BoutSafetyRankerService,
    SafetyRankerError,
    ScorerWeights,
    decimal_softmax_reference,
    shifted_logsumexp,
    shifted_softmax,
)
from fencing_piste_rank.fencer_ctx_prep.contracts import PisteCandidate, SquadPrepRequest
from fencing_piste_rank.piste_welford_norm.contracts import NormalizedPisteVector


def _make_req(squad_id: str, count: int = 3) -> SquadPrepRequest:
    return SquadPrepRequest(
        squad_id=squad_id,
        coach_level="national",
        target_weapon="mixed",
        bout_format="pool_5",
        max_ground_ohm=5.0,
        requested_count=count,
        eval_utc="2026-12-07T10:00:00Z",
        weapon_quotas={"foil": 0.4, "epee": 0.35, "sabre": 0.25},
        max_consecutive_weapon=1,
    )


def _make_cand(piste_id: str, weapon: str = "foil", logit: float = 2.0) -> tuple[PisteCandidate, NormalizedPisteVector]:
    cand = PisteCandidate(
        piste_id=piste_id,
        hall_zone="MainArena",
        weapon=weapon,
        strip_surface="woven_inox",
        strip_conductivity_ms=90.0,
        ground_resistance_ohm=1.2,
        ambient_humidity_pct=50.0,
        bout_wait_minutes=15.0,
        scoring_box_id="FAV-01",
        last_calib_utc="2026-12-07T08:00:00Z",
        calib_start_utc=None,
        calib_end_utc=None,
        calib_reason="",
        base_affinity_logit=logit,
    )
    vec = NormalizedPisteVector(
        piste_id=piste_id,
        weapon=weapon,
        raw_values={
            "strip_conductivity_ms": 90.0,
            "ambient_humidity_pct": 50.0,
            "bout_wait_minutes": 15.0,
            "ground_resistance_ohm": 1.2,
        },
        z_scores={
            "strip_conductivity_ms": 0.9,
            "ambient_humidity_pct": 0.3,
            "bout_wait_minutes": 0.2,
            "ground_resistance_ohm": 0.7,
        },
        zero_variance_flags=(),
        clipped_features=(),
    )
    return cand, vec


class TestBoutSafetyRanker(unittest.TestCase):
    def test_shifted_softmax_extreme_logits_matches_decimal_reference(self) -> None:
        logits = [500.0, 499.2, -500.0, 495.0]
        probs = shifted_softmax(logits, temperature=1.0)
        ref = decimal_softmax_reference(logits, temperature=1.0, precision=50)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        for p, r in zip(probs, ref):
            self.assertLess(abs(p - r), 1e-6)

    def test_shifted_logsumexp_extreme_range_no_overflow(self) -> None:
        pos_lse = shifted_logsumexp([500.0, 500.0])
        neg_lse = shifted_logsumexp([-500.0, -500.0])
        self.assertAlmostEqual(pos_lse, 500.0 + math.log(2.0), places=9)
        self.assertAlmostEqual(neg_lse, -500.0 + math.log(2.0), places=9)

    def test_strict_batch_invariance_single_vs_batch_eight(self) -> None:
        svc_single = BoutSafetyRankerService(active_config_hash="hash-v1")
        svc_batch = BoutSafetyRankerService(active_config_hash="hash-v1")

        c_target, v_target = _make_cand("PISTE-TARGET", "epee", logit=3.1)
        req_target = _make_req("SQ-TARGET", count=1)
        solo_out = svc_single.score_slate(req_target, [c_target], [v_target])

        batch_items = [(req_target, [c_target], [v_target])]
        for idx in range(1, 8):
            c_other, v_other = _make_cand(f"PISTE-PAD-{idx}", "foil", logit=float(idx) * 2.5)
            c_extra, v_extra = _make_cand(f"PISTE-PAD-B-{idx}", "sabre", logit=-float(idx))
            batch_items.append((_make_req(f"SQ-PAD-{idx}", count=2), [c_other, c_extra], [v_other, v_extra]))

        batch_outs = svc_batch.score_batch_requests(batch_items)
        self.assertEqual(len(batch_outs), 8)
        solo_score = solo_out.scored_pistes[0].calibrated_score
        batch_score = batch_outs[0].scored_pistes[0].calibrated_score
        self.assertLess(abs(solo_score - batch_score), 1e-6)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        svc = BoutSafetyRankerService(active_config_hash="cfg-hash-1")
        c1, v1 = _make_cand("P1", "foil", 2.0)
        req = _make_req("SQ-CACHE")

        first = svc.score_slate(req, [c1], [v1], config_hash="cfg-hash-1")
        second = svc.score_slate(req, [c1], [v1], config_hash="cfg-hash-1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(svc.cache_stats().hits, 1)

        evicted = svc.invalidate_for_policy("cfg-hash-2", reason="policy_bump")
        self.assertEqual(evicted, 1)
        third = svc.score_slate(req, [c1], [v1], config_hash="cfg-hash-2")
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "cfg-hash-2")

    def test_extreme_candidate_logit_produces_finite_calibrated_score(self) -> None:
        svc = BoutSafetyRankerService(active_config_hash="cfg-1")
        c_pos, v_pos = _make_cand("P-POS", "foil", logit=500.0)
        c_neg, v_neg = _make_cand("P-NEG", "sabre", logit=-500.0)
        out = svc.score_slate(_make_req("SQ-EXTREME"), [c_pos, c_neg], [v_pos, v_neg])
        for item in out.scored_pistes:
            self.assertTrue(math.isfinite(item.calibrated_score))
            self.assertTrue(all(math.isfinite(p) for p in item.head_probs))
        self.assertGreater(out.scored_pistes[0].calibrated_score, out.scored_pistes[1].calibrated_score)

    def test_mismatched_lengths_or_invalid_temperature_raises(self) -> None:
        svc = BoutSafetyRankerService()
        c1, _ = _make_cand("P1")
        with self.assertRaises(SafetyRankerError):
            svc.score_slate(_make_req("SQ"), [c1], [])
        with self.assertRaises(SafetyRankerError):
            shifted_softmax([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
