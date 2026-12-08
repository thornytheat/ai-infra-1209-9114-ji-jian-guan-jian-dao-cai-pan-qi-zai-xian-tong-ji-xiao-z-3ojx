"""Unit tests for piste_welford_norm single-pass online standardization."""

from __future__ import annotations

import math
import statistics
import unittest

from fencing_piste_rank.piste_welford_norm import (
    DEFAULT_NORM_EPS,
    PISTE_NUMERIC_FEATURES,
    PisteWelfordNormService,
    WelfordAccumulator,
    WelfordNormError,
)


def _make_record(piste_id: str, cond: float, hum: float, wait: float, ohm: float) -> dict:
    return {
        "piste_id": piste_id,
        "weapon": "foil",
        "strip_conductivity_ms": cond,
        "ambient_humidity_pct": hum,
        "bout_wait_minutes": wait,
        "ground_resistance_ohm": ohm,
    }


class TestPisteWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PisteWelfordNormService(eps=DEFAULT_NORM_EPS)

    def test_welford_large_offset_avoids_cancellation(self) -> None:
        # Naive E[x^2] - E[x]^2 suffers catastrophic cancellation around 1e5 + small delta
        offsets = [1e5 + 0.01, 1e5 + 0.02, 1e5 + 0.03, 1e5 + 0.04, 1e5 + 0.05]
        acc = WelfordAccumulator("strip_conductivity_ms")
        acc.update_many(offsets)
        snap = acc.snapshot()
        expected_var = statistics.pvariance(offsets)
        self.assertGreater(snap.variance, 0.0)
        self.assertLess(abs(snap.variance - expected_var), 1e-12)
        self.assertTrue(math.isfinite(snap.std_safe))

    def test_zero_variance_constant_features_no_div_zero(self) -> None:
        records = [
            _make_record("P1", 100000.0, 50.0, 15.0, 1.5),
            _make_record("P2", 100000.0, 50.0, 15.0, 1.5),
            _make_record("P3", 100000.0, 50.0, 15.0, 1.5),
        ]
        report = self.svc.normalize_batch(records)
        self.assertEqual(set(report.zero_variance_features), set(PISTE_NUMERIC_FEATURES))
        for vec in report.vectors:
            for feat in PISTE_NUMERIC_FEATURES:
                self.assertEqual(vec.z_scores[feat], 0.0)
                self.assertTrue(math.isfinite(vec.z_scores[feat]))

    def test_eps_placed_inside_sqrt_with_exact_mean_centering(self) -> None:
        records = [
            _make_record("P1", 1e5 + 1e-3, 48.0, 10.0, 1.0),
            _make_record("P2", 1e5 + 3e-3, 52.0, 20.0, 2.0),
        ]
        report = self.svc.normalize_batch(records)
        cond_state = report.moments["strip_conductivity_ms"]
        expected_std = math.sqrt(cond_state.variance + DEFAULT_NORM_EPS)
        self.assertAlmostEqual(cond_state.std_safe, expected_std, places=14)
        expected_z = (records[0]["strip_conductivity_ms"] - cond_state.mean) / expected_std
        self.assertAlmostEqual(report.vectors[0].z_scores["strip_conductivity_ms"], expected_z, places=14)
        self.assertAlmostEqual(report.vectors[0].z_scores["strip_conductivity_ms"], -1.0, places=5)

    def test_transform_with_frozen_reference_moments_is_sample_independent(self) -> None:
        ref = self.svc.moments_from_dict(
            {
                "strip_conductivity_ms": {"mean": 85.0, "variance": 25.0, "count": 50},
                "ambient_humidity_pct": {"mean": 50.0, "variance": 16.0, "count": 50},
                "bout_wait_minutes": {"mean": 12.0, "variance": 9.0, "count": 50},
                "ground_resistance_ohm": {"mean": 1.5, "variance": 0.25, "count": 50},
            }
        )
        single = self.svc.normalize_batch([_make_record("P1", 90.0, 54.0, 15.0, 1.0)], reference_moments=ref)
        multi = self.svc.normalize_batch(
            [
                _make_record("P1", 90.0, 54.0, 15.0, 1.0),
                _make_record("P2", 70.0, 62.0, 5.0, 3.0),
            ],
            reference_moments=ref,
        )
        self.assertEqual(single.moment_source, "reference")
        self.assertEqual(single.vectors[0].z_scores, multi.vectors[0].z_scores)

    def test_z_score_clipping_bounds_outliers(self) -> None:
        ref = self.svc.moments_from_dict(
            {
                "strip_conductivity_ms": {"mean": 80.0, "variance": 1.0, "count": 10},
                "ambient_humidity_pct": {"mean": 50.0, "variance": 1.0, "count": 10},
                "bout_wait_minutes": {"mean": 10.0, "variance": 1.0, "count": 10},
                "ground_resistance_ohm": {"mean": 1.0, "variance": 1.0, "count": 10},
            }
        )
        vec = self.svc.transform_one(_make_record("P-EXTREME", 500.0, 50.0, 10.0, 1.0), ref)
        self.assertEqual(vec.z_scores["strip_conductivity_ms"], 8.0)
        self.assertIn("strip_conductivity_ms", vec.clipped_features)

    def test_nonfinite_input_raises_welford_error(self) -> None:
        with self.assertRaises(WelfordNormError):
            self.svc.fit_moments([_make_record("P-INF", float("inf"), 50.0, 10.0, 1.0)])


if __name__ == "__main__":
    unittest.main()
