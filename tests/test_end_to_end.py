"""End-to-end integration tests covering pipeline, CLI, ThreadingHTTPServer API, and WAL fallback."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from fencing_piste_rank.cli import main as cli_main
from fencing_piste_rank.pipeline import FencingRerankPipeline, load_json_file
from fencing_piste_rank.salle_policy_vault import PolicyConflictError
from fencing_piste_rank.server import create_server


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestEndToEndFencingPisteRank(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = _project_root()
        self.db_path = Path(self.tmp_dir.name) / "e2e_salle.sqlite"
        self.policy_path = self.root / "configs" / "salle_rerank_policy.json"
        self.seed_path = self.root / "configs" / "fencing_strips_seed.json"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_end_to_end_demo_ranks_diversifies_excludes_calib_and_logs(self) -> None:
        pipeline = FencingRerankPipeline(
            db_path=self.db_path,
            policy_path=self.policy_path,
            seed_path=self.seed_path,
        )
        try:
            demo = pipeline.run_demo()
            first = demo["first_run"]
            self.assertTrue(demo["cached_run_hit"])
            excluded_ids = {item["piste_id"] for item in first["excluded_pistes"]}
            # PISTE-S02 is inside [09:50Z, 10:20Z) at eval_utc=10:00Z; PISTE-E02 ends at 10:00Z (allowed)
            self.assertIn("PISTE-S02", excluded_ids)
            self.assertEqual(first["max_consecutive_weapon"], 1)
            self.assertTrue(demo["chain_check"]["valid"])
            self.assertEqual(demo["chain_check"]["total_entries"], 2)
        finally:
            pipeline.close()

    def test_degraded_dirty_strips_pipeline_run(self) -> None:
        pipeline = FencingRerankPipeline(
            db_path=self.db_path,
            policy_path=self.policy_path,
            seed_path=self.seed_path,
        )
        try:
            res = pipeline.run_degraded()
            self.assertLess(res["extreme_logits_max_decimal_error"], 1e-6)
            dr = res["degraded_rank"]
            excluded_ids = {item["piste_id"] for item in dr["excluded_pistes"]}
            # PISTE-D01 starts at 10:00Z (closed start -> excluded), PISTE-D02 ends at 10:00Z (open end -> allowed)
            self.assertIn("PISTE-D01", excluded_ids)
            self.assertNotIn("PISTE-D02", excluded_ids)
            self.assertGreaterEqual(dr["prep_diagnostics"]["rejected_count"], 3)
            self.assertEqual(res["eval_buckets"]["empty_pool_count"], 1)
            self.assertEqual(res["eval_buckets"]["all_negative_bucket_count"], 1)
        finally:
            pipeline.close()

    def test_policy_publish_invalidates_ranker_calib_and_log_caches(self) -> None:
        pipeline = FencingRerankPipeline(
            db_path=self.db_path,
            policy_path=self.policy_path,
            seed_path=self.seed_path,
        )
        try:
            req = load_json_file(self.root / "sample_data" / "bout_queue_requests.json")
            r1 = pipeline.rank_bout_queue(req, request_id="INV-1")
            r2 = pipeline.rank_bout_queue(req, request_id="INV-2")
            self.assertFalse(r1["score_cache_hit"])
            self.assertTrue(r2["score_cache_hit"])
            self.assertTrue(r2["rerank_cache_hit"])

            new_policy = load_json_file(self.policy_path)
            new_policy["policy_name"] = "salle-updated-v2"
            new_policy["temperature"] = 1.4
            pub = pipeline.publish_policy(
                {"expected_version": 1, "policy": new_policy, "author": "e2e-test", "note": "bump"}
            )
            self.assertEqual(pub["published"]["version"], 2)
            self.assertGreaterEqual(pub["invalidation_broadcast"]["evicted_counts"]["bout_safety_ranker"], 1)

            r3 = pipeline.rank_bout_queue(req, request_id="INV-3")
            self.assertFalse(r3["score_cache_hit"])
            self.assertFalse(r3["rerank_cache_hit"])
            self.assertEqual(r3["config_hash"], pub["published"]["config_hash"])

            with self.assertRaises(PolicyConflictError):
                pipeline.publish_policy(
                    {"expected_version": 1, "policy": new_policy, "author": "stale", "note": "conflict"}
                )
        finally:
            pipeline.close()

    def test_unwritable_nested_sqlite_falls_back_to_memory(self) -> None:
        blocker_file = Path(self.tmp_dir.name) / "blocker_file"
        blocker_file.write_text("not a directory", encoding="utf-8")
        unwritable_db = blocker_file / "nested.sqlite"

        pipeline = FencingRerankPipeline(
            db_path=unwritable_db,
            policy_path=self.policy_path,
            seed_path=self.seed_path,
        )
        try:
            self.assertTrue(pipeline.repo.fallback_mode)
            health = pipeline.health_summary()
            self.assertEqual(health["storage_mode"], "memory_fallback")
            demo = pipeline.run_demo()
            self.assertTrue(demo["chain_check"]["valid"])
        finally:
            pipeline.close()

    def test_http_server_routes_rank_publish_conflict_and_export(self) -> None:
        httpd, pipeline = create_server(
            host="127.0.0.1",
            port=0,
            db_path=str(self.db_path),
            policy_path=str(self.policy_path),
            seed_path=str(self.seed_path),
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            with urllib.request.urlopen(f"{base}/routes", timeout=3) as resp:
                routes_body = json.loads(resp.read().decode("utf-8"))
                paths = {item["path"] for item in routes_body["routes"]}
                self.assertIn("/api/pistes/rank", paths)

            req_data = load_json_file(self.root / "sample_data" / "bout_queue_requests.json")
            rank_req = urllib.request.Request(
                f"{base}/api/pistes/rank",
                data=json.dumps(req_data).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(rank_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                ranked = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ranked["squad_id"], "CLUB-U17-OPEN-01")

            stale_pub = urllib.request.Request(
                f"{base}/api/policy/publish",
                data=json.dumps(
                    {"expected_version": 99, "policy": load_json_file(self.policy_path)}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(stale_pub, timeout=3)
            self.assertEqual(ctx.exception.code, 409)
            ctx.exception.close()

            export_dest = Path(self.tmp_dir.name) / "http_export.json"
            exp_req = urllib.request.Request(
                f"{base}/api/logs/export",
                data=json.dumps({"export_path": str(export_dest)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(exp_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(export_dest.is_file())
        finally:
            httpd.shutdown()
            httpd.server_close()
            pipeline.close()
            thread.join(timeout=2)

    def test_cli_demo_and_log_export_subcommands(self) -> None:
        export_path = Path(self.tmp_dir.name) / "cli_export.json"
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["--db", str(self.db_path), "demo"])
        self.assertEqual(rc_demo, 0)
        self.assertEqual(json.loads(buf_demo.getvalue())["mode"], "demo")

        buf_verify = io.StringIO()
        with contextlib.redirect_stdout(buf_verify):
            rc_verify = cli_main(["--db", str(self.db_path), "log-verify"])
        self.assertEqual(rc_verify, 0)
        self.assertTrue(json.loads(buf_verify.getvalue())["valid"])

        buf_export = io.StringIO()
        with contextlib.redirect_stdout(buf_export):
            rc_export = cli_main(["--db", str(self.db_path), "log-export", "--out", str(export_path)])
        self.assertEqual(rc_export, 0)
        self.assertTrue(export_path.is_file())


if __name__ == "__main__":
    unittest.main()
