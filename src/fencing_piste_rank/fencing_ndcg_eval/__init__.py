"""Public facade for offline NDCG@k, MRR, Recall@k, and weapon diversity evaluation."""

from __future__ import annotations

from .contracts import (
    BucketEvalSummary,
    EvalMetricsReport,
    EvalSuiteError,
    QueryEvalCase,
    QueryEvalOutcome,
)
from .service import (
    FencingNdcgEvalService,
    compute_dcg_at_k,
    compute_weapon_ild,
)

__all__ = [
    "BucketEvalSummary",
    "EvalMetricsReport",
    "EvalSuiteError",
    "FencingNdcgEvalService",
    "QueryEvalCase",
    "QueryEvalOutcome",
    "compute_dcg_at_k",
    "compute_weapon_ild",
]
