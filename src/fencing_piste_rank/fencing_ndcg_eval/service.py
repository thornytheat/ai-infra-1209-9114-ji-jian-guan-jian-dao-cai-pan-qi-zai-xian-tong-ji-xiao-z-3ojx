"""Offline ranking and diversity evaluation service with safe degenerate bucket isolation."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from fencing_piste_rank.weapon_div_mix.contracts import MixedPisteEntry

from .contracts import (
    BucketEvalSummary,
    EvalMetricsReport,
    EvalSuiteError,
    QueryEvalCase,
    QueryEvalOutcome,
)


def compute_dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Compute standard base-2 log discounted cumulative gain up to cutoff k."""
    if k <= 0:
        raise EvalSuiteError(f"cutoff k must be positive, got {k}")
    dcg = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        gain = (2.0 ** float(rel)) - 1.0 if float(rel) > 0.0 else 0.0
        dcg += gain / math.log2(idx + 1.0)
    return dcg


def compute_weapon_ild(weapons: Sequence[str], k: int | None = None) -> tuple[float, int]:
    """Compute intra-list weapon diversity (1 - same-weapon pair ratio) and max streak."""
    sliced = list(weapons[:k]) if k is not None else list(weapons)
    n = len(sliced)
    if n == 0:
        return 0.0, 0

    max_streak = 0
    cur_streak = 0
    prev: str | None = None
    for w in sliced:
        if w == prev:
            cur_streak += 1
        else:
            cur_streak = 1
            prev = w
        if cur_streak > max_streak:
            max_streak = cur_streak

    if n == 1:
        return 1.0, max_streak

    total_pairs = n * (n - 1) // 2
    diff_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if sliced[i] != sliced[j]:
                diff_pairs += 1
    return diff_pairs / total_pairs, max_streak


class FencingNdcgEvalService:
    """Evaluates NDCG@k, MRR, Recall@k, and weapon ILD while isolating degenerate buckets."""

    def parse_cases(self, raw_queries: Sequence[Mapping[str, Any]]) -> list[QueryEvalCase]:
        """Parse raw benchmark JSON query dictionaries into typed QueryEvalCase objects."""
        cases: list[QueryEvalCase] = []
        for idx, item in enumerate(raw_queries):
            if not isinstance(item, Mapping):
                raise EvalSuiteError(f"Query item at index {idx} must be a mapping")
            query_id = str(item.get("query_id", f"Q-{idx}")).strip() or f"Q-{idx}"
            raw_ids = item.get("ranked_ids", [])
            raw_weapons = item.get("ranked_weapons", [])
            raw_rels = item.get("relevance_by_id", {})
            if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
                raise EvalSuiteError(f"{query_id}: ranked_ids must be a sequence")
            if not isinstance(raw_weapons, Sequence) or isinstance(raw_weapons, (str, bytes)):
                raise EvalSuiteError(f"{query_id}: ranked_weapons must be a sequence")
            if not isinstance(raw_rels, Mapping):
                raise EvalSuiteError(f"{query_id}: relevance_by_id must be a mapping")
            ranked_ids = tuple(str(x) for x in raw_ids)
            ranked_weapons = tuple(str(w).strip().lower() for w in raw_weapons)
            if ranked_weapons and len(ranked_weapons) != len(ranked_ids):
                raise EvalSuiteError(
                    f"{query_id}: ranked_weapons length ({len(ranked_weapons)}) != ranked_ids ({len(ranked_ids)})"
                )
            rels: dict[str, float] = {}
            for doc_id, grade in raw_rels.items():
                val = float(grade)
                if not math.isfinite(val) or val < 0.0:
                    raise EvalSuiteError(f"{query_id}: negative or non-finite relevance {doc_id}={grade!r}")
                rels[str(doc_id)] = val
            cases.append(
                QueryEvalCase(
                    query_id=query_id,
                    ranked_ids=ranked_ids,
                    ranked_weapons=ranked_weapons,
                    relevance_by_id=rels,
                )
            )
        return cases

    def case_from_mix_entries(
        self,
        query_id: str,
        entries: Sequence[MixedPisteEntry],
        relevance_by_id: Mapping[str, float],
    ) -> QueryEvalCase:
        """Build an evaluation case directly from weapon_div_mix output entries."""
        return QueryEvalCase(
            query_id=query_id,
            ranked_ids=tuple(e.piste.piste_id for e in entries),
            ranked_weapons=tuple(e.piste.weapon for e in entries),
            relevance_by_id={str(k): float(v) for k, v in relevance_by_id.items()},
        )

    def evaluate_single_query(self, case: QueryEvalCase, k: int) -> QueryEvalOutcome:
        """Score one query with explicit EMPTY_POOL / NO_RELEVANT_ITEMS / ALL_NEGATIVE_BUCKET handling."""
        if k <= 0:
            raise EvalSuiteError(f"cutoff k must be positive, got {k}")

        pool_size = len(case.ranked_ids)
        positive_rel_map = {doc_id: rel for doc_id, rel in case.relevance_by_id.items() if rel > 0.0}
        relevant_total = len(positive_rel_map)
        ild, max_streak = compute_weapon_ild(case.ranked_weapons, k=k)

        if pool_size == 0:
            return QueryEvalOutcome(
                query_id=case.query_id,
                status_code="EMPTY_POOL",
                ndcg_at_k=0.0,
                mrr=0.0,
                recall_at_k=0.0,
                precision_at_k=0.0,
                ild_weapon=0.0,
                max_consecutive_weapon=0,
                relevant_total=relevant_total,
                pool_size=0,
            )

        ranked_rels = [float(case.relevance_by_id.get(doc_id, 0.0)) for doc_id in case.ranked_ids]
        all_pool_non_positive = all(r <= 0.0 for r in ranked_rels)

        if relevant_total == 0:
            # Distinguish explicit all-zero labels in pool vs completely empty relevance dictionary
            status = "ALL_NEGATIVE_BUCKET" if (case.relevance_by_id and all_pool_non_positive) else "NO_RELEVANT_ITEMS"
            return QueryEvalOutcome(
                query_id=case.query_id,
                status_code=status,
                ndcg_at_k=0.0,
                mrr=0.0,
                recall_at_k=0.0,
                precision_at_k=0.0,
                ild_weapon=ild,
                max_consecutive_weapon=max_streak,
                relevant_total=0,
                pool_size=pool_size,
            )

        ideal_rels = sorted(positive_rel_map.values(), reverse=True)
        idcg = compute_dcg_at_k(ideal_rels, k)
        dcg = compute_dcg_at_k(ranked_rels, k)
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        top_k_ids = case.ranked_ids[:k]
        hits_in_k = sum(1 for doc_id in top_k_ids if positive_rel_map.get(doc_id, 0.0) > 0.0)
        recall = hits_in_k / relevant_total
        precision = hits_in_k / len(top_k_ids) if top_k_ids else 0.0

        mrr = 0.0
        for rank_idx, doc_id in enumerate(case.ranked_ids, start=1):
            if positive_rel_map.get(doc_id, 0.0) > 0.0:
                mrr = 1.0 / rank_idx
                break

        return QueryEvalOutcome(
            query_id=case.query_id,
            status_code="VALID",
            ndcg_at_k=ndcg,
            mrr=mrr,
            recall_at_k=recall,
            precision_at_k=precision,
            ild_weapon=ild,
            max_consecutive_weapon=max_streak,
            relevant_total=relevant_total,
            pool_size=pool_size,
        )

    def evaluate_suite(
        self, cases: Sequence[QueryEvalCase], k: int = 5
    ) -> EvalMetricsReport:
        """Aggregate query metrics separating valid queries from degenerate buckets."""
        if k <= 0:
            raise EvalSuiteError(f"cutoff k must be positive, got {k}")
        if not cases:
            empty_buckets = BucketEvalSummary(
                total_queries=0,
                valid_queries=0,
                empty_pool_count=0,
                empty_relevant_count=0,
                all_negative_bucket_count=0,
                zero_hit_valid_count=0,
            )
            return EvalMetricsReport(
                cutoff_k=k,
                macro_ndcg_all=0.0,
                valid_only_ndcg=0.0,
                valid_only_mrr=0.0,
                valid_only_recall=0.0,
                valid_only_precision=0.0,
                mean_weapon_ild=0.0,
                max_streak_observed=0,
                buckets=empty_buckets,
                per_query=(),
            )

        outcomes = tuple(self.evaluate_single_query(case, k=k) for case in cases)
        valid_outcomes = [o for o in outcomes if o.status_code == "VALID"]
        empty_pool_count = sum(1 for o in outcomes if o.status_code == "EMPTY_POOL")
        empty_rel_count = sum(1 for o in outcomes if o.status_code == "NO_RELEVANT_ITEMS")
        all_neg_count = sum(1 for o in outcomes if o.status_code == "ALL_NEGATIVE_BUCKET")
        zero_hit_valid = sum(1 for o in valid_outcomes if o.recall_at_k == 0.0)

        macro_ndcg_all = sum(o.ndcg_at_k for o in outcomes) / len(outcomes)
        if valid_outcomes:
            valid_ndcg = sum(o.ndcg_at_k for o in valid_outcomes) / len(valid_outcomes)
            valid_mrr = sum(o.mrr for o in valid_outcomes) / len(valid_outcomes)
            valid_recall = sum(o.recall_at_k for o in valid_outcomes) / len(valid_outcomes)
            valid_precision = sum(o.precision_at_k for o in valid_outcomes) / len(valid_outcomes)
        else:
            valid_ndcg = 0.0
            valid_mrr = 0.0
            valid_recall = 0.0
            valid_precision = 0.0

        non_empty_pools = [o for o in outcomes if o.pool_size > 0]
        mean_ild = (
            sum(o.ild_weapon for o in non_empty_pools) / len(non_empty_pools)
            if non_empty_pools
            else 0.0
        )
        max_streak = max((o.max_consecutive_weapon for o in non_empty_pools), default=0)

        buckets = BucketEvalSummary(
            total_queries=len(outcomes),
            valid_queries=len(valid_outcomes),
            empty_pool_count=empty_pool_count,
            empty_relevant_count=empty_rel_count,
            all_negative_bucket_count=all_neg_count,
            zero_hit_valid_count=zero_hit_valid,
        )
        return EvalMetricsReport(
            cutoff_k=k,
            macro_ndcg_all=macro_ndcg_all,
            valid_only_ndcg=valid_ndcg,
            valid_only_mrr=valid_mrr,
            valid_only_recall=valid_recall,
            valid_only_precision=valid_precision,
            mean_weapon_ild=mean_ild,
            max_streak_observed=max_streak,
            buckets=buckets,
            per_query=outcomes,
        )
