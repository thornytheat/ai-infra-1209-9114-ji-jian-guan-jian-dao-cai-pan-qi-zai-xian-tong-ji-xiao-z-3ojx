"""Unit tests for boxcalib_age_rerank half-open UTC calibration windows and age reranking."""

from __future__ import annotations

import unittest

from fencing_piste_rank.bout_safety_ranker.contracts import ScoredPiste
from fencing_piste_rank.boxcalib_age_rerank import (
    BoxCalibAgeRerankService,
    BoxCalibError,
    CalibrationWindow,
    is_within_half_open_window,
)
from fencing_piste_rank.weapon_div_mix.contracts import MixedPisteEntry


def _mixed_entry(
    piste_id: str,
    weapon: str,
    score: float,
    last_calib_utc: str | None,
    calib_start_utc: str | None = None,
    calib_end_utc: str | None = None,
    calib_reason: str = "",
) -> MixedPisteEntry:
    scored = ScoredPiste(
        piste_id=piste_id,
        weapon=weapon,
        hall_zone="MainArena",
        scoring_box_id=f"BOX-{piste_id}",
        raw_logit=score,
        head_logits=(score, 0.0, 0.0, 0.0),
        head_probs=(0.7, 0.1, 0.1, 0.1),
        head_logsumexp=score,
        calibrated_score=score,
        ground_margin_ohm=3.2,
        last_calib_utc=last_calib_utc,
        calib_start_utc=calib_start_utc,
        calib_end_utc=calib_end_utc,
        calib_reason=calib_reason,
    )
    return MixedPisteEntry(
        mix_rank=1,
        piste=scored,
        adjusted_score=score,
        streak_penalty=0.0,
        consecutive_run_length=1,
        quota_bucket_used=weapon,
    )


class TestBoxCalibAgeRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BoxCalibAgeRerankService(
            active_config_hash="cfg-v1",
            freshness_half_life_hours=12.0,
            calib_grace_seconds=0,
        )

    def test_half_open_boundary_closed_start_and_open_end(self) -> None:
        start = "2026-12-07T10:00:00Z"
        end = "2026-12-07T10:30:00Z"
        hit_start, code_start = is_within_half_open_window(start, start, end)
        hit_mid, _ = is_within_half_open_window("2026-12-07T10:15:00Z", start, end)
        hit_end, code_end = is_within_half_open_window(end, start, end)

        self.assertTrue(hit_start)
        self.assertEqual(code_start, "EXCLUDED_AT_CLOSED_START")
        self.assertTrue(hit_mid)
        self.assertFalse(hit_end)
        self.assertEqual(code_end, "ALLOWED_AT_OPEN_END")

    def test_adjacent_calibration_windows_do_not_overlap_or_gap(self) -> None:
        w1 = CalibrationWindow("P1", "FAV-1", "2026-12-07T09:30:00Z", "2026-12-07T10:00:00Z", "shim")
        w2 = CalibrationWindow("P2", "FAV-2", "2026-12-07T10:00:00Z", "2026-12-07T10:30:00Z", "ground_mesh")
        blocked, opened = self.svc.check_windows([w1, w2], "2026-12-07T10:00:00Z")
        self.assertEqual([w.piste_id for w in blocked], ["P2"])
        self.assertEqual([w.piste_id for w in opened], ["P1"])

    def test_timezone_offset_normalized_for_window_check(self) -> None:
        # 18:00+08:00 == 10:00Z, strictly inside [09:50Z, 10:10Z)
        entries = [
            _mixed_entry(
                "P-OFFSET",
                "foil",
                9.0,
                "2026-12-07T08:00:00Z",
                "2026-12-07T09:50:00Z",
                "2026-12-07T10:10:00Z",
                "scoring_box_calibration",
            )
        ]
        res = self.svc.apply_calibration_gate("SQ-TZ", "2026-12-07T18:00:00+08:00", entries)
        self.assertEqual(len(res.final_slots), 0)
        self.assertEqual(res.excluded_pistes[0].reason_code, "SCORING_BOX_CALIBRATING")

    def test_freshness_bonus_prefers_recently_calibrated_piste_on_close_scores(self) -> None:
        entries = [
            _mixed_entry("P-STALE", "foil", 8.00, "2026-12-06T00:00:00Z"),
            _mixed_entry("P-FRESH", "epee", 7.98, "2026-12-07T09:55:00Z"),
        ]
        res = self.svc.apply_calibration_gate("SQ-FRESH", "2026-12-07T10:00:00Z", entries)
        self.assertEqual(res.final_slots[0].piste_id, "P-FRESH")
        self.assertGreater(res.final_slots[0].freshness_factor, res.final_slots[1].freshness_factor)

    def test_config_hash_invalidation_clears_rerank_cache(self) -> None:
        entries = [_mixed_entry("P1", "foil", 8.0, "2026-12-07T09:00:00Z")]
        first = self.svc.apply_calibration_gate("SQ-C", "2026-12-07T10:00:00Z", entries, config_hash="cfg-v1")
        second = self.svc.apply_calibration_gate("SQ-C", "2026-12-07T10:00:00Z", entries, config_hash="cfg-v1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        evicted = self.svc.invalidate_for_policy("cfg-v2", reason="policy_change")
        self.assertEqual(evicted, 1)
        third = self.svc.apply_calibration_gate("SQ-C", "2026-12-07T10:00:00Z", entries, config_hash="cfg-v2")
        self.assertFalse(third.cache_hit)

    def test_inverted_calibration_window_quarantined_and_raises_on_direct_check(self) -> None:
        with self.assertRaises(BoxCalibError):
            is_within_half_open_window(
                "2026-12-07T10:00:00Z",
                "2026-12-07T11:00:00Z",
                "2026-12-07T10:30:00Z",
            )
        entries = [
            _mixed_entry(
                "P-INV",
                "sabre",
                8.0,
                "2026-12-07T09:00:00Z",
                "2026-12-07T11:00:00Z",
                "2026-12-07T10:30:00Z",
            )
        ]
        res = self.svc.apply_calibration_gate("SQ-INV", "2026-12-07T10:00:00Z", entries)
        self.assertEqual(res.excluded_pistes[0].reason_code, "INVERTED_CALIB_WINDOW")


if __name__ == "__main__":
    unittest.main()
