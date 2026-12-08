"""Unit tests for piste_rank_log hash-chained logging, tamper checks, and atomic export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fencing_piste_rank.piste_rank_log import (
    GENESIS_PREV_HASH,
    PisteRankLogService,
    RankLogError,
)
from fencing_piste_rank.salle_wal_repo import SalleWalRepo


class TestPisteRankLog(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "rank_log.sqlite"
        self.repo = SalleWalRepo(self.db_path)
        self.log_svc = PisteRankLogService(self.repo, active_config_hash="hash-v1")

    def tearDown(self) -> None:
        self.repo.close()
        self.tmp_dir.cleanup()

    def test_empty_chain_verifies_valid_with_genesis_head(self) -> None:
        res = self.log_svc.verify_chain()
        self.assertTrue(res.valid)
        self.assertEqual(res.total_entries, 0)
        self.assertEqual(res.head_hash, GENESIS_PREV_HASH)

    def test_hash_chain_links_consecutive_entries(self) -> None:
        e1 = self.log_svc.append_entry("REQ-1", "SQ-1", "hash-v1", {"slots": ["P1", "P2"]})
        e2 = self.log_svc.append_entry("REQ-2", "SQ-2", "hash-v1", {"slots": ["P3"]})
        self.assertEqual(e1.prev_hash, GENESIS_PREV_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        res = self.log_svc.verify_chain()
        self.assertTrue(res.valid)
        self.assertEqual(res.head_hash, e2.entry_hash)

    def test_tamper_verification_detects_modified_payload(self) -> None:
        e1 = self.log_svc.append_entry("REQ-1", "SQ-1", "hash-v1", {"slots": ["P1"]})
        self.log_svc.append_entry("REQ-2", "SQ-2", "hash-v1", {"slots": ["P2"]})
        self.repo.tamper_log_payload_for_audit(e1.seq_id, {"slots": ["P999"]})

        check = self.log_svc.verify_chain()
        self.assertFalse(check.valid)
        self.assertEqual(check.tampered_seq_id, e1.seq_id)
        self.assertEqual(check.reason_code, "HASH_CHAIN_TAMPERED")

    def test_atomic_json_export_writes_verified_file_without_leftover_tmp(self) -> None:
        self.log_svc.append_entry("REQ-1", "SQ-1", "hash-v1", {"slots": ["P1", "P2"]})
        export_file = Path(self.tmp_dir.name) / "exports" / "audit_log.json"
        receipt = self.log_svc.export_atomic_json(export_file)
        self.assertTrue(export_file.is_file())
        self.assertEqual(receipt.entry_count, 1)
        leftover_tmps = list(export_file.parent.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])
        loaded = json.loads(export_file.read_text(encoding="utf-8"))
        self.assertEqual(loaded["chain_head_hash"], receipt.chain_head_hash)

    def test_export_refuses_tampered_chain(self) -> None:
        e1 = self.log_svc.append_entry("REQ-1", "SQ-1", "hash-v1", {"slots": ["P1"]})
        self.repo.tamper_log_payload_for_audit(e1.seq_id, {"slots": ["FORGED"]})
        export_file = Path(self.tmp_dir.name) / "blocked.json"
        with self.assertRaises(RankLogError):
            self.log_svc.export_atomic_json(export_file)
        self.assertFalse(export_file.exists())

    def test_policy_invalidation_tracks_previous_hashes_and_clears_cache(self) -> None:
        self.log_svc.append_entry("REQ-1", "SQ-1", "hash-v1", {"slots": ["P1"]})
        cached_list = self.log_svc.list_entries(config_hash="hash-v1")
        self.assertEqual(len(cached_list), 1)
        evicted = self.log_svc.invalidate_for_policy("hash-v2", reason="policy_publish")
        self.assertEqual(evicted, 1)
        self.assertEqual(self.log_svc.active_config_hash, "hash-v2")
        self.assertIn("hash-v1", self.log_svc.invalidated_hashes)


if __name__ == "__main__":
    unittest.main()
