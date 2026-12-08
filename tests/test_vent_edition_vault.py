"""Unit tests for vent_edition_vault WAL optimistic lock, blocker-path fallback, and cache invalidation."""

import json
import tempfile
import unittest
from pathlib import Path

from tunnel_vent_rag.jetfan_cite_ledger import JetfanCiteLedgerService
from tunnel_vent_rag.section_acl_pruner import AclPolicyConfig, SectionAclPrunerService
from tunnel_vent_rag.smoke_rev_resolver import SmokeRevResolverService
from tunnel_vent_rag.vent_edition_vault import VentEditionVaultService
from tunnel_vent_rag.vent_wal_store import StaleVersionError, VentWalStore


def _load_seed():
    root = Path(__file__).resolve().parents[1]
    acl = json.loads((root / "configs" / "tunnel_acl_policy.json").read_text(encoding="utf-8"))
    plans = json.loads((root / "configs" / "vent_plans_seed.json").read_text(encoding="utf-8"))
    return plans["plans"], acl


class TestVentEditionVault(unittest.TestCase):
    def setUp(self) -> None:
        self.plans, self.acl = _load_seed()

    def test_stale_expected_version_rejected_and_blocker_path_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "blocker"
            blocker.write_text("file-blocking-dir", encoding="utf-8")

            store = VentWalStore(
                db_path=blocker / "nested.sqlite",
                seed_editions=self.plans,
                seed_acl_policy=self.acl,
            )
            self.assertTrue(store.degraded_fallback)
            self.assertIsNotNone(store.fallback_reason)
            self.assertTrue(Path(store.effective_db_path).exists())

            vault = VentEditionVaultService(store)
            snap = vault.current_snapshot()
            res = vault.revoke_plan(plan_id="SOP-S1-CO-V1", expected_version=snap.version)
            self.assertEqual(res.new_version, snap.version + 1)

            # Re-submitting the stale version must raise StaleVersionError
            with self.assertRaises(StaleVersionError) as ctx:
                vault.revoke_plan(plan_id="SOP-N1-FIRE-V2", expected_version=snap.version)
            self.assertEqual(ctx.exception.expected_version, snap.version)
            self.assertEqual(ctx.exception.actual_version, snap.version + 1)

    def test_transition_updates_config_hash_and_invalidates_three_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VentWalStore(
                db_path=Path(tmpdir) / "vault.sqlite3",
                seed_editions=self.plans,
                seed_acl_policy=self.acl,
            )
            snap = store.load_snapshot()
            pruner = SectionAclPrunerService(AclPolicyConfig.from_dict(self.acl), snap.config_hash)
            resolver = SmokeRevResolverService(snap.config_hash)
            ledger = JetfanCiteLedgerService(snap.config_hash)
            vault = VentEditionVaultService(store, pruner, resolver, ledger)

            # Warm summaries/caches under initial config_hash
            ledger.summarize()
            self.assertTrue(ledger.summarize().cache_hit)

            new_plan = {
                "plan_id": "SOP-N1-FIRE-V3",
                "edition_version": 3,
                "status": "active",
                "section_id": "SEC-N1",
                "bore": "left_bore",
                "cross_passages": ["XC-01", "XC-02"],
                "hazard_mode": "fire_smoke",
                "required_clearance": 1,
                "allowed_roles": ["duty_monitor", "shift_leader", "tunnel_chief"],
                "effective_start_utc": "2026-06-01T00:00:00Z",
                "effective_end_utc": "2028-06-01T00:00:00Z",
                "tags": ["jetfan"],
                "clauses": [
                    {
                        "clause_id": "SOP-N1-FIRE-V3-C1",
                        "fan_ids": ["JF-N01", "JF-N02"],
                        "action": "左线SEC-N1火灾启动JF-N01、JF-N02以3.0m/s正向控烟。",
                        "wind_speed_mps": 3.0,
                        "direction": "forward",
                        "damper_state": "open",
                        "ips_weight": 1.0,
                    }
                ],
            }
            outcome = vault.supersede_plan(
                new_plan_id="SOP-N1-FIRE-V3",
                supersedes_plan_id="SOP-N1-FIRE-V2",
                expected_version=snap.version,
                plan_payload=new_plan,
            )
            self.assertNotEqual(outcome.new_config_hash, snap.config_hash)
            self.assertEqual(
                set(outcome.invalidated_targets),
                {"section_acl_pruner", "smoke_rev_resolver", "jetfan_cite_ledger"},
            )
            self.assertEqual(pruner.active_config_hash, outcome.new_config_hash)
            self.assertEqual(resolver.active_config_hash, outcome.new_config_hash)
            self.assertEqual(ledger.active_config_hash, outcome.new_config_hash)
            self.assertEqual(pruner.invalidation_count, 1)
            self.assertEqual(resolver.invalidation_count, 1)
            self.assertEqual(ledger.invalidation_count, 1)

    def test_publish_new_plan_persists_across_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "persist.sqlite3"
            store1 = VentWalStore(db_file, self.plans, self.acl)
            vault1 = VentEditionVaultService(store1)
            snap1 = vault1.current_snapshot()
            vault1.publish_plan(
                plan_id="SOP-S3-VIS-V1",
                expected_version=snap1.version,
                plan_payload={
                    "edition_version": 1,
                    "status": "active",
                    "section_id": "SEC-S3",
                    "bore": "right_bore",
                    "hazard_mode": "visibility_drop",
                    "effective_start_utc": "2026-01-01T00:00:00Z",
                    "effective_end_utc": "2028-01-01T00:00:00Z",
                    "clauses": [],
                },
            )

            store2 = VentWalStore(db_file, self.plans, self.acl)
            vault2 = VentEditionVaultService(store2)
            inv2 = vault2.inventory()
            self.assertEqual(inv2.version, snap1.version + 1)
            self.assertIn("SOP-S3-VIS-V1", inv2.active_plan_ids)

    def test_revoke_nonexistent_plan_raises_key_error_without_version_bump(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VentWalStore(Path(tmpdir) / "vault.sqlite3", self.plans, self.acl)
            vault = VentEditionVaultService(store)
            v_before = vault.current_snapshot().version
            with self.assertRaises(KeyError):
                vault.revoke_plan(plan_id="SOP-DOES-NOT-EXIST", expected_version=v_before)
            self.assertEqual(vault.current_snapshot().version, v_before)

    def test_inventory_partitions_active_superseded_and_revoked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VentWalStore(Path(tmpdir) / "vault.sqlite3", self.plans, self.acl)
            inv = VentEditionVaultService(store).inventory()
            self.assertIn("SOP-N1-FIRE-V2", inv.active_plan_ids)
            self.assertIn("SOP-N1-FIRE-V1", inv.superseded_plan_ids)
            self.assertIn("SOP-N2-FIRE-REVOKED", inv.revoked_plan_ids)

    def test_audit_events_record_bootstrap_and_transitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VentWalStore(Path(tmpdir) / "vault.sqlite3", self.plans, self.acl)
            vault = VentEditionVaultService(store)
            vault.revoke_plan(plan_id="SOP-S1-CO-V1", expected_version=1)
            events = vault.list_audit_events()
            self.assertEqual([e["action"] for e in events], ["bootstrap", "revoke"])
            self.assertEqual([e["version"] for e in events], [1, 2])


if __name__ == "__main__":
    unittest.main()
