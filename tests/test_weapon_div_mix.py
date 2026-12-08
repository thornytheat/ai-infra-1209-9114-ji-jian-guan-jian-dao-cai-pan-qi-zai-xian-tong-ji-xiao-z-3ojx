"""Unit tests for weapon_div_mix sliding-window diversification and quota conservation."""

from __future__ import annotations

import unittest

from fencing_piste_rank.bout_safety_ranker.contracts import ScoredPiste
from fencing_piste_rank.weapon_div_mix import (
    WeaponDivMixService,
    WeaponMixError,
    allocate_largest_remainder,
)


def _scored(piste_id: str, weapon: str, score: float) -> ScoredPiste:
    return ScoredPiste(
        piste_id=piste_id,
        weapon=weapon,
        hall_zone="MainArena",
        scoring_box_id="FAV-01",
        raw_logit=score,
        head_logits=(score, 0.0, 0.0, 0.0),
        head_probs=(0.7, 0.1, 0.1, 0.1),
        head_logsumexp=score,
        calibrated_score=score,
        ground_margin_ohm=3.5,
        last_calib_utc="2026-12-07T08:00:00Z",
        calib_start_utc=None,
        calib_end_utc=None,
        calib_reason="",
    )


class TestWeaponDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WeaponDivMixService(default_penalty=0.25, default_window=3)

    def test_largest_remainder_exact_integer_conservation(self) -> None:
        for total in (1, 2, 3, 5, 7, 10, 13):
            alloc = allocate_largest_remainder(
                total_slots=total,
                quotas={"foil": 0.4, "epee": 0.35, "sabre": 0.25},
            )
            self.assertTrue(alloc.conservation_verified)
            self.assertEqual(sum(alloc.allocated_slots.values()), total)

    def test_largest_remainder_handles_capacity_shortfall_with_conservation(self) -> None:
        alloc = allocate_largest_remainder(
            total_slots=6,
            quotas={"foil": 0.5, "epee": 0.3, "sabre": 0.2},
            available_counts={"foil": 1, "epee": 4, "sabre": 4},
        )
        self.assertEqual(alloc.allocated_slots["foil"], 1)
        self.assertEqual(sum(alloc.allocated_slots.values()), 6)
        self.assertTrue(alloc.conservation_verified)

    def test_sliding_window_prevents_consecutive_weapon_streak(self) -> None:
        # Even though foil scores dominate top 3, diversification avoids consecutive foil-foil-foil
        pistes = [
            _scored("F1", "foil", 9.9),
            _scored("F2", "foil", 9.8),
            _scored("F3", "foil", 9.7),
            _scored("E1", "epee", 8.5),
            _scored("E2", "epee", 8.4),
            _scored("S1", "sabre", 8.2),
            _scored("S2", "sabre", 8.1),
        ]
        policy = self.svc.build_policy(
            requested_count=6,
            weapon_quotas={"foil": 0.34, "epee": 0.33, "sabre": 0.33},
            max_consecutive_weapon=1,
        )
        report = self.svc.diversify_slate(pistes, policy)
        self.assertEqual(len(report.entries), 6)
        self.assertEqual(report.max_observed_streak, 1)
        self.assertEqual(report.weapon_distribution, {"foil": 2, "epee": 2, "sabre": 2})

    def test_tie_breaking_is_deterministic_across_input_order(self) -> None:
        pistes_a = [
            _scored("F1", "foil", 8.0),
            _scored("E1", "epee", 8.0),
            _scored("S1", "sabre", 8.0),
        ]
        pistes_b = list(reversed(pistes_a))
        policy = self.svc.build_policy(
            requested_count=3,
            weapon_quotas={"foil": 0.34, "epee": 0.33, "sabre": 0.33},
            max_consecutive_weapon=1,
        )
        rep_a = self.svc.diversify_slate(pistes_a, policy)
        rep_b = self.svc.diversify_slate(pistes_b, policy)
        self.assertEqual(
            [e.piste.piste_id for e in rep_a.entries],
            [e.piste.piste_id for e in rep_b.entries],
        )

    def test_zero_requested_slots_returns_empty_slate(self) -> None:
        policy = self.svc.build_policy(
            requested_count=0,
            weapon_quotas={"foil": 0.4, "epee": 0.35, "sabre": 0.25},
        )
        rep = self.svc.diversify_slate([_scored("F1", "foil", 5.0)], policy)
        self.assertEqual(len(rep.entries), 0)
        self.assertEqual(sum(rep.allocation.allocated_slots.values()), 0)

    def test_invalid_quota_or_weapon_raises_weapon_mix_error(self) -> None:
        with self.assertRaises(WeaponMixError):
            allocate_largest_remainder(4, {"foil": 0.0, "epee": 0.0, "sabre": 0.0})
        policy = self.svc.build_policy(2, {"foil": 0.5, "epee": 0.5, "sabre": 0.0})
        with self.assertRaises(WeaponMixError):
            self.svc.diversify_slate([_scored("X1", "cane", 1.0)], policy)


if __name__ == "__main__":
    unittest.main()
