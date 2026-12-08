"""End-to-end orchestration pipeline wiring all eight fencing piste ranking subpackages."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from fencing_piste_rank.bout_safety_ranker import (
    BoutSafetyRankerService,
    ScorerWeights,
    decimal_softmax_reference,
    shifted_softmax,
)
from fencing_piste_rank.boxcalib_age_rerank import BoxCalibAgeRerankService
from fencing_piste_rank.fencer_ctx_prep import FencerCtxPrepService
from fencing_piste_rank.fencing_ndcg_eval import FencingNdcgEvalService
from fencing_piste_rank.piste_rank_log import PisteRankLogService
from fencing_piste_rank.piste_welford_norm import PisteWelfordNormService
from fencing_piste_rank.salle_policy_vault import (
    PolicyPublishCommand,
    PolicyRollbackCommand,
    SallePolicyVaultService,
)
from fencing_piste_rank.salle_wal_repo import SalleWalRepo
from fencing_piste_rank.weapon_div_mix import WeaponDivMixService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_json_file(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


class FencingRerankPipeline:
    """Facade coordinating context prep, normalization, scoring, mixing, calibration, vault, log, and eval."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        root = _project_root()
        resolved_db = db_path or os.environ.get("SALLE_DB_PATH") or (root / "data" / "salle_piste.sqlite")
        resolved_policy = policy_path or os.environ.get("SALLE_POLICY_PATH") or (
            root / "configs" / "salle_rerank_policy.json"
        )
        resolved_seed = seed_path or os.environ.get("SALLE_STRIPS_SEED_PATH") or (
            root / "configs" / "fencing_strips_seed.json"
        )
        self._root = root
        self._seed_path = Path(resolved_seed)
        initial_policy = load_json_file(resolved_policy) if Path(resolved_policy).is_file() else None

        self.repo = SalleWalRepo(resolved_db)
        self.policy_vault = SallePolicyVaultService(self.repo, initial_policy=initial_policy)
        active = self.policy_vault.get_active_policy()

        self.ctx_prep = FencerCtxPrepService(
            default_max_ground_ohm=float(active.policy.get("max_ground_ohm", 5.0))
        )
        self.welford_norm = PisteWelfordNormService()
        self.safety_ranker = BoutSafetyRankerService(active_config_hash=active.config_hash)
        self.weapon_mixer = WeaponDivMixService(
            default_penalty=float(active.policy.get("diversity_penalty", 0.25))
        )
        self.calib_reranker = BoxCalibAgeRerankService(
            active_config_hash=active.config_hash,
            freshness_half_life_hours=float(active.policy.get("freshness_half_life_hours", 12.0)),
            calib_grace_seconds=int(active.policy.get("calib_grace_seconds", 0)),
        )
        self.rank_log = PisteRankLogService(self.repo, active_config_hash=active.config_hash)
        self.eval_suite = FencingNdcgEvalService()

        # Wire cache invalidation subscribers to policy vault
        self.policy_vault.register_subscriber("bout_safety_ranker", self.safety_ranker)
        self.policy_vault.register_subscriber("boxcalib_age_rerank", self.calib_reranker)
        self.policy_vault.register_subscriber("piste_rank_log", self.rank_log)

    def close(self) -> None:
        self.repo.close()

    def _active_weights_and_moments(self) -> tuple[str, dict[str, Any], ScorerWeights, dict[str, Any] | None]:
        active = self.policy_vault.get_active_policy()
        pol = active.policy
        w = pol["weights"]
        weights = ScorerWeights(
            conductivity=float(w["conductivity"]),
            ground_margin=float(w["ground_margin"]),
            humidity_comfort=float(w["humidity_comfort"]),
            wait_urgency=float(w["wait_urgency"]),
            temperature=float(pol.get("temperature", 1.0)),
        )
        ref_moments = None
        if "reference_moments" in pol:
            ref_moments = self.welford_norm.moments_from_dict(pol["reference_moments"])
        self.calib_reranker.configure_policy(
            config_hash=active.config_hash,
            freshness_half_life_hours=float(pol.get("freshness_half_life_hours", 12.0)),
            calib_grace_seconds=int(pol.get("calib_grace_seconds", 0)),
        )
        return active.config_hash, pol, weights, ref_moments

    def rank_bout_queue(
        self,
        payload: Mapping[str, Any],
        request_id: str | None = None,
        use_batch_moments: bool = False,
    ) -> dict[str, Any]:
        """Execute full 8-stage ranking pipeline and append hash-chained audit receipt."""
        config_hash, pol, weights, ref_moments = self._active_weights_and_moments()

        merged = dict(payload)
        if "weapon_quotas" not in merged:
            merged["weapon_quotas"] = pol["weapon_quotas"]
        if "max_consecutive_weapon" not in merged:
            merged["max_consecutive_weapon"] = pol["max_consecutive_weapon"]
        if "max_ground_ohm" not in merged:
            merged["max_ground_ohm"] = pol["max_ground_ohm"]
        if "candidates" not in merged and self._seed_path.is_file():
            seed_data = load_json_file(self._seed_path)
            merged["candidates"] = seed_data.get("strips", [])
            merged.setdefault("eval_utc", seed_data.get("eval_utc", "2026-12-07T10:00:00Z"))

        prep = self.ctx_prep.prepare_context(merged)
        chosen_moments = None if use_batch_moments else ref_moments
        norm_report = self.welford_norm.normalize_batch(
            prep.candidates,
            reference_moments=chosen_moments,
        )
        score_outcome = self.safety_ranker.score_slate(
            request=prep.request,
            candidates=prep.candidates,
            vectors=norm_report.vectors,
            weights=weights,
            config_hash=config_hash,
        )
        mix_policy = self.weapon_mixer.build_policy(
            requested_count=prep.request.requested_count,
            weapon_quotas=prep.request.weapon_quotas,
            max_consecutive_weapon=prep.request.max_consecutive_weapon,
            diversity_penalty=float(pol.get("diversity_penalty", 0.25)),
        )
        mix_report = self.weapon_mixer.diversify_slate(
            scored_pistes=score_outcome.scored_pistes,
            policy=mix_policy,
        )
        rerank_result = self.calib_reranker.apply_calibration_gate(
            squad_id=prep.request.squad_id,
            eval_utc=prep.request.eval_utc,
            mixed_entries=mix_report.entries,
            max_consecutive_weapon=prep.request.max_consecutive_weapon,
            config_hash=config_hash,
        )

        req_id = request_id or f"REQ-{uuid.uuid4().hex[:12]}"
        log_entry = self.rank_log.append_rerank_result(
            request_id=req_id,
            result=rerank_result,
            extra_meta={
                "prep_rejected": len(prep.rejected),
                "moment_source": norm_report.moment_source,
            },
        )

        return {
            "request_id": req_id,
            "squad_id": prep.request.squad_id,
            "eval_utc": prep.request.eval_utc,
            "config_hash": config_hash,
            "storage_mode": "memory_fallback" if self.repo.fallback_mode else "sqlite_wal",
            "prep_diagnostics": asdict(prep.diagnostics),
            "prep_rejected": [asdict(r) for r in prep.rejected],
            "welford_zero_variance_features": list(norm_report.zero_variance_features),
            "score_cache_hit": score_outcome.cache_hit,
            "quota_allocation": asdict(mix_report.allocation),
            "rerank_cache_hit": rerank_result.cache_hit,
            "final_slots": [asdict(s) for s in rerank_result.final_slots],
            "excluded_pistes": [asdict(e) for e in rerank_result.excluded_pistes],
            "weapon_counts": dict(rerank_result.weapon_counts),
            "max_consecutive_weapon": rerank_result.max_consecutive_weapon,
            "audit_log": {
                "seq_id": log_entry.seq_id,
                "prev_hash": log_entry.prev_hash,
                "entry_hash": log_entry.entry_hash,
            },
        }

    def publish_policy(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        cmd = PolicyPublishCommand(
            expected_version=int(payload["expected_version"]),
            policy=dict(payload["policy"]),
            author=str(payload.get("author", "salle-director")),
            note=str(payload.get("note", "api_publish")),
        )
        version_obj, broadcast = self.policy_vault.publish_policy(cmd)
        self._active_weights_and_moments()
        return {
            "published": asdict(version_obj),
            "invalidation_broadcast": asdict(broadcast),
        }

    def rollback_policy(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        cmd = PolicyRollbackCommand(
            expected_version=int(payload["expected_version"]),
            target_version=int(payload["target_version"]),
            author=str(payload.get("author", "salle-director")),
            note=str(payload.get("note", "api_rollback")),
        )
        version_obj, broadcast = self.policy_vault.rollback_policy(cmd)
        self._active_weights_and_moments()
        return {
            "rolled_back_to": asdict(version_obj),
            "invalidation_broadcast": asdict(broadcast),
        }

    def evaluate_benchmark(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        cutoff_k = int(payload.get("k", 4))
        raw_queries: Sequence[Mapping[str, Any]] = payload.get("queries", [])
        cases = self.eval_suite.parse_cases(raw_queries)
        report = self.eval_suite.evaluate_suite(cases, k=cutoff_k)
        return asdict(report)

    def health_summary(self) -> dict[str, Any]:
        active = self.policy_vault.get_active_policy()
        repo_status = self.repo.health_status()
        chain_status = self.rank_log.verify_chain()
        return {
            "status": "ok",
            "service": "fencing-piste-rank",
            "policy_version": active.version,
            "config_hash": active.config_hash,
            "storage_mode": "memory_fallback" if repo_status.fallback_mode else "sqlite_wal",
            "wal_enabled": repo_status.wal_enabled,
            "fallback_reason": repo_status.fallback_reason,
            "rank_cache_stats": asdict(self.safety_ranker.cache_stats()),
            "calib_cache_size": self.calib_reranker.cache_size,
            "log_chain_valid": chain_status.valid,
            "log_entries": chain_status.total_entries,
        }

    def run_demo(self) -> dict[str, Any]:
        req_path = self._root / "sample_data" / "bout_queue_requests.json"
        eval_path = self._root / "sample_data" / "fencing_eval_bench.json"
        req_payload = load_json_file(req_path)
        eval_payload = load_json_file(eval_path)

        first_run = self.rank_bout_queue(req_payload, request_id="DEMO-RUN-1")
        cached_run = self.rank_bout_queue(req_payload, request_id="DEMO-RUN-2")
        eval_summary = self.evaluate_benchmark(eval_payload)
        chain_check = asdict(self.rank_log.verify_chain())

        return {
            "mode": "demo",
            "first_run": first_run,
            "cached_run_hit": cached_run["score_cache_hit"],
            "eval_summary": eval_summary,
            "chain_check": chain_check,
        }

    def run_degraded(self) -> dict[str, Any]:
        dirty_path = self._root / "sample_data" / "boxcalib_dirty_strips.json"
        eval_path = self._root / "sample_data" / "fencing_eval_bench.json"
        dirty_payload = load_json_file(dirty_path)
        eval_payload = load_json_file(eval_path)

        degraded_rank = self.rank_bout_queue(
            dirty_payload,
            request_id="DEGRADED-RUN-1",
            use_batch_moments=True,
        )
        extreme_logits = [500.0, 498.5, -500.0]
        float_probs = shifted_softmax(extreme_logits)
        dec_probs = decimal_softmax_reference(extreme_logits)
        max_err = max(abs(a - b) for a, b in zip(float_probs, dec_probs))

        eval_summary = self.evaluate_benchmark(eval_payload)
        return {
            "mode": "degraded",
            "degraded_rank": degraded_rank,
            "extreme_logits_max_decimal_error": max_err,
            "eval_buckets": eval_summary["buckets"],
        }
