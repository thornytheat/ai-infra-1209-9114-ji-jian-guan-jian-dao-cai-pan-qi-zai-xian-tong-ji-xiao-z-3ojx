"""Unit tests for fencing_ndcg_eval offline metrics and degenerate bucket isolation."""

from __future__ import annotations

import math
import unittest

from fencing_piste_rank.fencing_ndcg_eval import (
    EvalSuiteError,
    FencingNdcgEvalService,
    QueryEvalCase,
    compute_weapon_ild,
)


class TestFencingNdcgEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FencingNdcgEvalService()

    def test_ideal_ranking_achieves_perfect_ndcg_mrr_and_recall(self) -> None:
        case = QueryEvalCase(
            query_id="Q-IDEAL",
            ranked_ids=("P1", "P2", "P3"),
            ranked_weapons=("foil", "epee", "sabre"),
            relevance_by_id={"P1": 3.0, "P2": 2.0, "P3": 1.0},
        )
        out = self.svc.evaluate_single_query(case, k=3)
        self.assertEqual(out.status_code, "VALID")
        self.assertAlmostEqual(out.ndcg_at_k, 1.0, places=12)
        self.assertAlmostEqual(out.mrr, 1.0, places=12)
        self.assertAlmostEqual(out.recall_at_k, 1.0, places=12)
        self.assertAlmostEqual(out.ild_weapon, 1.0, places=12)

    def test_empty_relevant_set_safe_zero_no_div_zero(self) -> None:
        case = QueryEvalCase(
            query_id="Q-EMPTY-REL",
            ranked_ids=("P1", "P2"),
            ranked_weapons=("foil", "epee"),
            relevance_by_id={},
        )
        out = self.svc.evaluate_single_query(case, k=3)
        self.assertEqual(out.status_code, "NO_RELEVANT_ITEMS")
        self.assertEqual(out.ndcg_at_k, 0.0)
        self.assertEqual(out.recall_at_k, 0.0)
        self.assertEqual(out.mrr, 0.0)

    def test_empty_pool_isolated_without_crash(self) -> None:
        case = QueryEvalCase(
            query_id="Q-EMPTY-POOL",
            ranked_ids=(),
            ranked_weapons=(),
            relevance_by_id={"P1": 2.0},
        )
        out = self.svc.evaluate_single_query(case, k=4)
        self.assertEqual(out.status_code, "EMPTY_POOL")
        self.assertEqual(out.ndcg_at_k, 0.0)
        self.assertEqual(out.ild_weapon, 0.0)

    def test_all_negative_bucket_isolated_from_valid_mean(self) -> None:
        valid_case = QueryEvalCase(
            query_id="Q-VAL",
            ranked_ids=("P1", "P2"),
            ranked_weapons=("foil", "sabre"),
            relevance_by_id={"P1": 2.0, "P2": 0.0},
        )
        all_neg = QueryEvalCase(
            query_id="Q-ALL-NEG",
            ranked_ids=("N1", "N2", "N3"),
            ranked_weapons=("foil", "foil", "foil"),
            relevance_by_id={"N1": 0.0, "N2": 0.0, "N3": 0.0},
        )
        report = self.svc.evaluate_suite([valid_case, all_neg], k=3)
        self.assertEqual(report.buckets.valid_queries, 1)
        self.assertEqual(report.buckets.all_negative_bucket_count, 1)
        self.assertAlmostEqual(report.valid_only_ndcg, 1.0, places=12)
        self.assertAlmostEqual(report.macro_ndcg_all, 0.5, places=12)

    def test_weapon_ild_and_streak_calculation(self) -> None:
        ild_alt, streak_alt = compute_weapon_ild(["foil", "epee", "sabre", "foil"])
        ild_mono, streak_mono = compute_weapon_ild(["foil", "foil", "foil"])
        self.assertGreater(ild_alt, 0.8)
        self.assertEqual(streak_alt, 1)
        self.assertEqual(ild_mono, 0.0)
        self.assertEqual(streak_mono, 3)

    def test_empty_suite_and_invalid_cutoff_handling(self) -> None:
        empty_report = self.svc.evaluate_suite([], k=4)
        self.assertEqual(empty_report.buckets.total_queries, 0)
        self.assertTrue(math.isfinite(empty_report.valid_only_ndcg))
        with self.assertRaises(EvalSuiteError):
            self.svc.evaluate_suite([], k=0)


if __name__ == "__main__":
    unittest.main()
