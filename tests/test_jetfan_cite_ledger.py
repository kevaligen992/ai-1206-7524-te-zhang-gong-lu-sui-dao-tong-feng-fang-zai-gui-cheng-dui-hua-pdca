"""Unit tests for jetfan_cite_ledger SHA-256 hash chain, cache, and atomic export."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tunnel_vent_rag.jetfan_cite_ledger import JetfanCiteLedgerService


class TestJetfanCiteLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = JetfanCiteLedgerService(initial_config_hash="hash-1")

    def test_hash_chain_links_entries_and_verifies_zero_revoked_citations(self) -> None:
        e1 = self.ledger.append_record(
            turn_id="T1",
            operator_id="op_1",
            shift_role="duty_monitor",
            decision="CHECKLIST_ISSUED",
            abstained=False,
            cited_plan_ids=("SOP-N2-FIRE-V3",),
            cited_clause_ids=("SOP-N2-FIRE-V3-C1",),
            revoked_blocked_plan_ids=("SOP-N2-FIRE-REVOKED",),
        )
        e2 = self.ledger.append_record(
            turn_id="T2",
            operator_id="op_1",
            shift_role="duty_monitor",
            decision="REFUSED_OOD",
            abstained=True,
            abstain_reason="ABSTAIN_OOD_DOMAIN_MISMATCH",
            acl_denied_plan_ids=("SOP-SHAFT-V1-HV",),
        )
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.entry_count, 2)
        self.assertEqual(ver.total_cited_revoked, 0)

    def test_tampered_entry_breaks_chain_verification(self) -> None:
        e1 = self.ledger.append_record(
            turn_id="T1",
            operator_id="op_1",
            shift_role="duty_monitor",
            decision="CHECKLIST_ISSUED",
            abstained=False,
            cited_plan_ids=("SOP-N1-FIRE-V2",),
        )
        e2 = self.ledger.append_record(
            turn_id="T2",
            operator_id="op_1",
            shift_role="duty_monitor",
            decision="CHECKLIST_ISSUED",
            abstained=False,
            cited_plan_ids=("SOP-N2-FIRE-V3",),
        )
        tampered = replace(e1, decision="REFUSED_ACL")
        ver = self.ledger.verify_chain([tampered, e2])
        self.assertFalse(ver.valid)
        self.assertEqual(ver.broken_seq_no, 1)
        self.assertEqual(ver.reason, "ENTRY_HASH_TAMPERED")

    def test_atomic_json_export_writes_valid_json_without_leftover_tmp_files(self) -> None:
        self.ledger.append_record(
            turn_id="T1",
            operator_id="op_1",
            shift_role="duty_monitor",
            decision="CHECKLIST_ISSUED",
            abstained=False,
            cited_plan_ids=("SOP-N1-FIRE-V2",),
            cited_clause_ids=("SOP-N1-FIRE-V2-C1",),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "exports" / "ledger.json"
            receipt = self.ledger.export_json_atomic(target)
            self.assertTrue(target.is_file())
            self.assertTrue(receipt.chain_valid)
            self.assertGreater(receipt.bytes_written, 0)

            siblings = list(target.parent.iterdir())
            self.assertEqual([p.name for p in siblings], ["ledger.json"])
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(loaded["verification"]["valid"], True)
            self.assertEqual(len(loaded["entries"]), 1)

    def test_summary_cache_hit_and_config_hash_invalidation(self) -> None:
        self.ledger.append_record(
            turn_id="T1",
            operator_id="op_1",
            shift_role="duty_monitor",
            decision="CHECKLIST_ISSUED",
            abstained=False,
        )
        s1 = self.ledger.summarize("hash-1")
        s2 = self.ledger.summarize("hash-1")
        self.assertFalse(s1.cache_hit)
        self.assertTrue(s2.cache_hit)

        self.ledger.invalidate_cache("hash-2")
        s3 = self.ledger.summarize("hash-2")
        self.assertFalse(s3.cache_hit)
        self.assertEqual(s3.config_hash, "hash-2")
        self.assertEqual(self.ledger.invalidation_count, 1)

    def test_empty_ledger_verification_and_invalid_ids(self) -> None:
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.reason, "EMPTY_LEDGER")
        with self.assertRaises(ValueError):
            self.ledger.append_record(
                turn_id="",
                operator_id="op_1",
                shift_role="duty_monitor",
                decision="REFUSED_OOD",
                abstained=True,
            )

    def test_cited_revoked_overlap_is_counted_when_present(self) -> None:
        entry = self.ledger.append_record(
            turn_id="T-AUDIT",
            operator_id="op_1",
            shift_role="duty_monitor",
            decision="CHECKLIST_ISSUED",
            abstained=False,
            cited_plan_ids=("SOP-N2-FIRE-REVOKED",),
            revoked_blocked_plan_ids=("SOP-N2-FIRE-REVOKED",),
        )
        self.assertEqual(entry.cited_revoked_count, 1)
        self.assertEqual(self.ledger.verify_chain().total_cited_revoked, 1)


if __name__ == "__main__":
    unittest.main()
