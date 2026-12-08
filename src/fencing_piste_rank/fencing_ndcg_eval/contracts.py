"""Typed contracts for offline piste ranking evaluation and degenerate bucket isolation."""

from __future__ import annotations

from dataclasses import dataclass, field


class EvalSuiteError(ValueError):
    """Raised when evaluation query inputs or cutoff k parameters are invalid."""


@dataclass(frozen=True, slots=True)
class QueryEvalCase:
    query_id: str
    ranked_ids: tuple[str, ...]
    ranked_weapons: tuple[str, ...]
    relevance_by_id: dict[str, float]


@dataclass(frozen=True, slots=True)
class QueryEvalOutcome:
    query_id: str
    status_code: str
    ndcg_at_k: float
    mrr: float
    recall_at_k: float
    precision_at_k: float
    ild_weapon: float
    max_consecutive_weapon: int
    relevant_total: int
    pool_size: int


@dataclass(frozen=True, slots=True)
class BucketEvalSummary:
    total_queries: int
    valid_queries: int
    empty_pool_count: int
    empty_relevant_count: int
    all_negative_bucket_count: int
    zero_hit_valid_count: int


@dataclass(frozen=True, slots=True)
class EvalMetricsReport:
    cutoff_k: int
    macro_ndcg_all: float
    valid_only_ndcg: float
    valid_only_mrr: float
    valid_only_recall: float
    valid_only_precision: float
    mean_weapon_ild: float
    max_streak_observed: int
    buckets: BucketEvalSummary
    per_query: tuple[QueryEvalOutcome, ...] = field(default_factory=tuple)
