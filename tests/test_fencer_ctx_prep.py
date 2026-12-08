"""Unit tests for fencer_ctx_prep context parsing and candidate sanitization."""

from __future__ import annotations

import math
import unittest

from fencing_piste_rank.fencer_ctx_prep import (
    CtxPrepError,
    FencerCtxPrepService,
    normalize_weapon_label,
    parse_utc_timestamp,
)


def _base_payload() -> dict:
    return {
        "squad_id": "SQ-ALPHA-01",
        "coach_level": "national",
        "target_weapon": "mixed",
        "bout_format": "pool_5",
        "max_ground_ohm": 4.5,
        "requested_count": 3,
        "eval_utc": "2026-12-07T10:00:00Z",
        "candidates": [
            {
                "piste_id": "PISTE-01",
                "hall_zone": "MainArena",
                "weapon": "花剑",
                "strip_surface": "woven_inox",
                "strip_conductivity_ms": 90.0,
                "ground_resistance_ohm": 1.2,
                "ambient_humidity_pct": 50.0,
                "bout_wait_minutes": 15.0,
                "scoring_box_id": "FAV-01",
                "base_affinity_logit": 2.0,
            },
            {
                "piste_id": "PISTE-02",
                "hall_zone": "NorthHall",
                "weapon": "épée",
                "strip_surface": "copper_mesh",
                "strip_conductivity_ms": 88.5,
                "ground_resistance_ohm": 1.4,
                "ambient_humidity_pct": 51.0,
                "bout_wait_minutes": 12.0,
                "scoring_box_id": "SG-02",
                "base_affinity_logit": 1.8,
            },
        ],
    }


class TestFencerCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FencerCtxPrepService(default_max_ground_ohm=5.0)

    def test_weapon_alias_normalization(self) -> None:
        self.assertEqual(normalize_weapon_label("花剑"), "foil")
        self.assertEqual(normalize_weapon_label("Floret"), "foil")
        self.assertEqual(normalize_weapon_label("épée"), "epee")
        self.assertEqual(normalize_weapon_label("Saber"), "sabre")
        with self.assertRaises(CtxPrepError):
            normalize_weapon_label("longsword")

    def test_utc_timestamp_offset_equivalence(self) -> None:
        dt_z = parse_utc_timestamp("2026-12-07T10:00:00Z")
        dt_plus8 = parse_utc_timestamp("2026-12-07T18:00:00+08:00")
        self.assertEqual(dt_z, dt_plus8)

    def test_rejects_ground_resistance_breach_and_nonfinite_metrics(self) -> None:
        payload = _base_payload()
        payload["candidates"].append(
            {
                "piste_id": "PISTE-HIGH-OHM",
                "weapon": "sabre",
                "strip_conductivity_ms": 85.0,
                "ground_resistance_ohm": 6.2,
                "ambient_humidity_pct": 50.0,
                "bout_wait_minutes": 10.0,
            }
        )
        payload["candidates"].append(
            {
                "piste_id": "PISTE-NAN",
                "weapon": "foil",
                "strip_conductivity_ms": float("nan"),
                "ground_resistance_ohm": 1.0,
                "ambient_humidity_pct": 50.0,
                "bout_wait_minutes": 10.0,
            }
        )
        res = self.svc.prepare_context(payload)
        self.assertEqual(res.diagnostics.accepted_count, 2)
        reasons = {r.piste_id: r.reason_code for r in res.rejected}
        self.assertEqual(reasons["PISTE-HIGH-OHM"], "GROUND_RESISTANCE_BREACH")
        self.assertEqual(reasons["PISTE-NAN"], "NONFINITE_METRIC")

    def test_duplicate_piste_id_quarantined_deterministically(self) -> None:
        payload = _base_payload()
        dup = dict(payload["candidates"][0])
        dup["strip_conductivity_ms"] = 70.0
        payload["candidates"].append(dup)
        res = self.svc.prepare_context(payload)
        self.assertEqual(res.diagnostics.accepted_count, 2)
        self.assertEqual(res.rejected[0].reason_code, "DUPLICATE_PISTE_CONFLICT")
        kept = {c.piste_id: c for c in res.candidates}
        self.assertTrue(math.isclose(kept["PISTE-01"].strip_conductivity_ms, 90.0))

    def test_half_bounded_calib_window_rejected(self) -> None:
        payload = _base_payload()
        payload["candidates"].append(
            {
                "piste_id": "PISTE-HALF-WIN",
                "weapon": "sabre",
                "strip_conductivity_ms": 85.0,
                "ground_resistance_ohm": 1.1,
                "ambient_humidity_pct": 50.0,
                "bout_wait_minutes": 10.0,
                "calib_start_utc": "2026-12-07T09:50:00Z",
                "calib_end_utc": None,
            }
        )
        res = self.svc.prepare_context(payload)
        self.assertEqual(res.rejected[0].reason_code, "HALF_BOUNDED_CALIB_WINDOW")

    def test_empty_candidate_pool_returns_explicit_status(self) -> None:
        payload = _base_payload()
        payload["candidates"] = []
        res = self.svc.prepare_context(payload)
        self.assertEqual(res.diagnostics.status_code, "EMPTY_CANDIDATE_POOL")
        self.assertEqual(len(res.candidates), 0)

    def test_invalid_squad_metadata_raises_ctx_prep_error(self) -> None:
        payload = _base_payload()
        payload["coach_level"] = "grandmaster_invalid"
        with self.assertRaises(CtxPrepError):
            self.svc.prepare_context(payload)


if __name__ == "__main__":
    unittest.main()
