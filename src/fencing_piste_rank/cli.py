"""Command-line interface for fencing_piste_rank workflows and audit operations."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from fencing_piste_rank.pipeline import FencingRerankPipeline, load_json_file
from fencing_piste_rank.salle_policy_vault import PolicyConflictError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fencing-piste-rank",
        description="Fencing salle piste reranking, weapon diversification, and calibration window CLI",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to SQLite WAL database file (default: SALLE_DB_PATH or data/salle_piste.sqlite)",
    )
    parser.add_argument("--policy", default=None, help="Path to initial policy JSON")
    parser.add_argument("--seed", default=None, help="Path to seed strips JSON")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run standard end-to-end fencing piste ranking demo")
    sub.add_parser("degraded", help="Run dirty-strip, extreme-logit, and degenerate eval demo")
    sub.add_parser("health", help="Show active policy version, storage mode, and log chain health")

    rank_cmd = sub.add_parser("rank", help="Rank a bout queue request JSON file")
    rank_cmd.add_argument("--input", required=True, help="Path to bout queue request JSON")
    rank_cmd.add_argument("--request-id", default=None, help="Optional explicit request ID")
    rank_cmd.add_argument(
        "--batch-moments",
        action="store_true",
        help="Fit Welford moments on the incoming candidates instead of reference policy moments",
    )

    pub_cmd = sub.add_parser("policy-publish", help="Publish a new salle reranking policy version")
    pub_cmd.add_argument("--expected-version", type=int, required=True, help="Expected current active version")
    pub_cmd.add_argument("--input", required=True, help="Path to new policy JSON")
    pub_cmd.add_argument("--author", default="cli-operator", help="Policy author label")
    pub_cmd.add_argument("--note", default="cli_publish", help="Revision note")

    rb_cmd = sub.add_parser("policy-rollback", help="Roll back active policy to a prior version")
    rb_cmd.add_argument("--expected-version", type=int, required=True, help="Expected current active version")
    rb_cmd.add_argument("--target-version", type=int, required=True, help="Historical version to restore")
    rb_cmd.add_argument("--author", default="cli-operator", help="Rollback operator label")
    rb_cmd.add_argument("--note", default="cli_rollback", help="Rollback note")

    eval_cmd = sub.add_parser("eval", help="Run offline NDCG/MRR/Recall/ILD evaluation suite")
    eval_cmd.add_argument("--input", required=True, help="Path to evaluation benchmark JSON")

    sub.add_parser("log-verify", help="Verify SHA-256 hash chain integrity of ranking logs")
    exp_cmd = sub.add_parser("log-export", help="Atomically export verified ranking logs to JSON")
    exp_cmd.add_argument("--out", required=True, help="Destination JSON file path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    pipeline = FencingRerankPipeline(db_path=args.db, policy_path=args.policy, seed_path=args.seed)
    try:
        if args.command == "demo":
            result = pipeline.run_demo()
        elif args.command == "degraded":
            result = pipeline.run_degraded()
        elif args.command == "health":
            result = pipeline.health_summary()
        elif args.command == "rank":
            payload = load_json_file(Path(args.input))
            result = pipeline.rank_bout_queue(
                payload,
                request_id=args.request_id,
                use_batch_moments=bool(args.batch_moments),
            )
        elif args.command == "policy-publish":
            policy_doc = load_json_file(Path(args.input))
            result = pipeline.publish_policy(
                {
                    "expected_version": args.expected_version,
                    "policy": policy_doc,
                    "author": args.author,
                    "note": args.note,
                }
            )
        elif args.command == "policy-rollback":
            result = pipeline.rollback_policy(
                {
                    "expected_version": args.expected_version,
                    "target_version": args.target_version,
                    "author": args.author,
                    "note": args.note,
                }
            )
        elif args.command == "eval":
            eval_doc = load_json_file(Path(args.input))
            result = pipeline.evaluate_benchmark(eval_doc)
        elif args.command == "log-verify":
            result = asdict(pipeline.rank_log.verify_chain())
        elif args.command == "log-export":
            result = asdict(pipeline.rank_log.export_atomic_json(args.out))
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except PolicyConflictError as exc:
        print(json.dumps({"error": "POLICY_CONFLICT", "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 3
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
