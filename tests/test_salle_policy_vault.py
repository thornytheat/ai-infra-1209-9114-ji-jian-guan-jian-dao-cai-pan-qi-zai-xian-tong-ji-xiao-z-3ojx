"""Unit tests for salle_policy_vault optimistic locking and config_hash broadcasts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fencing_piste_rank.salle_policy_vault import (
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyPublishCommand,
    PolicyRollbackCommand,
    PolicyValidationError,
    SallePolicyVaultService,
)
from fencing_piste_rank.salle_wal_repo import SalleWalRepo


def _sample_policy(name: str = "salle-v2", foil_quota: float = 0.5) -> dict:
    return {
        "policy_name": name,
        "weights": {
            "conductivity": 0.4,
            "ground_margin": 0.25,
            "humidity_comfort": 0.15,
            "wait_urgency": 0.2,
        },
        "temperature": 1.2,
        "weapon_quotas": {"foil": foil_quota, "epee": 0.3, "sabre": 0.2},
        "max_consecutive_weapon": 1,
        "diversity_penalty": 0.3,
        "calib_grace_seconds": 30,
        "freshness_half_life_hours": 10.0,
        "max_ground_ohm": 4.5,
    }


class _MockSubscriber:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def invalidate_for_policy(self, new_config_hash: str, reason: str = "policy_update") -> int:
        self.events.append((new_config_hash, reason))
        return 3


class TestSallePolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "vault.sqlite"
        self.repo = SalleWalRepo(self.db_path)
        self.vault = SallePolicyVaultService(self.repo)

    def tearDown(self) -> None:
        self.repo.close()
        self.tmp_dir.cleanup()

    def test_bootstrap_seeds_version_one(self) -> None:
        active = self.vault.get_active_policy()
        self.assertEqual(active.version, 1)
        self.assertEqual(len(active.config_hash), 64)

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        v2, _ = self.vault.publish_policy(
            PolicyPublishCommand(expected_version=1, policy=_sample_policy("v2-live"), author="dir-a")
        )
        self.assertEqual(v2.version, 2)
        with self.assertRaises(PolicyConflictError):
            self.vault.publish_policy(
                PolicyPublishCommand(expected_version=1, policy=_sample_policy("stale-write"), author="dir-b")
            )
        self.assertEqual(self.vault.get_active_policy().policy["policy_name"], "v2-live")

    def test_publish_and_rollback_broadcast_config_hash_invalidation(self) -> None:
        sub_ranker = _MockSubscriber()
        sub_calib = _MockSubscriber()
        sub_log = _MockSubscriber()
        self.vault.register_subscriber("bout_safety_ranker", sub_ranker)
        self.vault.register_subscriber("boxcalib_age_rerank", sub_calib)
        self.vault.register_subscriber("piste_rank_log", sub_log)

        v2, b2 = self.vault.publish_policy(
            PolicyPublishCommand(expected_version=1, policy=_sample_policy("v2-new", foil_quota=0.6))
        )
        self.assertEqual(b2.action, "publish")
        self.assertEqual(b2.new_config_hash, v2.config_hash)
        self.assertEqual(b2.evicted_counts["bout_safety_ranker"], 3)

        v3, b3 = self.vault.rollback_policy(
            PolicyRollbackCommand(expected_version=2, target_version=1, author="dir-c")
        )
        self.assertEqual(v3.version, 3)
        self.assertEqual(b3.action, "rollback")
        self.assertEqual(sub_ranker.events[-1][0], v3.config_hash)
        self.assertEqual(sub_calib.events[-1][0], v3.config_hash)
        self.assertEqual(sub_log.events[-1][0], v3.config_hash)

    def test_rollback_rejects_stale_version_and_missing_target(self) -> None:
        with self.assertRaises(PolicyConflictError):
            self.vault.rollback_policy(PolicyRollbackCommand(expected_version=99, target_version=1))
        with self.assertRaises(PolicyNotFoundError):
            self.vault.rollback_policy(PolicyRollbackCommand(expected_version=1, target_version=404))

    def test_invalidation_events_persisted_in_sqlite_wal(self) -> None:
        self.vault.publish_policy(PolicyPublishCommand(expected_version=1, policy=_sample_policy("v2")))
        events = self.vault.list_invalidation_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["action"], "publish")
        self.assertEqual(events[0]["version"], 2)

    def test_invalid_policy_payload_rejected_before_tx(self) -> None:
        bad = _sample_policy("bad-temp")
        bad["temperature"] = -0.5
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(PolicyPublishCommand(expected_version=1, policy=bad))


if __name__ == "__main__":
    unittest.main()
