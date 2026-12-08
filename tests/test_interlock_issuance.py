"""Unit tests for interlocked checklist issuance, damper redlining, and ledger idempotency."""

import json
import tempfile
import unittest
from pathlib import Path

from tunnel_vent_rag.pipeline import TunnelVentPipeline
from tunnel_vent_rag.section_acl_pruner import OperatorAclContext
from tunnel_vent_rag.tunnel_ground_check import (
    GroundingEvidenceItem,
    TunnelGroundCheckService,
    detect_damper_state,
)


def _ev(
    clause_id: str,
    action_text: str,
    *,
    plan_id: str = "SOP-IL-V1",
    fan_ids=("JF-N04",),
    wind_speed_mps: float = 3.2,
    damper_state: str = "open",
    prerequisites=(),
) -> GroundingEvidenceItem:
    return GroundingEvidenceItem(
        clause_id=clause_id,
        plan_id=plan_id,
        edition_version=1,
        section_id="SEC-N2",
        bore="left_bore",
        action_text=action_text,
        fan_ids=fan_ids,
        wind_speed_mps=wind_speed_mps,
        direction="forward",
        damper_state=damper_state,
        bm25_raw=8.0,
        dense_raw=0.6,
        rrf_score=0.03,
        interlock_prerequisites=prerequisites,
    )


class TestDamperDetection(unittest.TestCase):
    def test_detect_open_and_closed_damper_states(self) -> None:
        self.assertEqual(detect_damper_state("排烟风阀全开并锁定。"), "open")
        self.assertEqual(detect_damper_state("开启横通道排烟风阀。"), "open")
        self.assertEqual(detect_damper_state("排烟风阀全关。"), "closed")
        self.assertEqual(detect_damper_state("关闭服务通道防火阀。"), "closed")
        self.assertIsNone(detect_damper_state("上游JF-N04维持3.2m/s定向推烟。"))


class TestInterlockedChecklist(unittest.TestCase):
    def setUp(self) -> None:
        self.checker = TunnelGroundCheckService()
        self.evidence = [
            _ev(
                "C-DAMPER",
                "火情扩散至XC-03横通道前，先开启XC-03横通道排烟风阀全开并锁定。",
                fan_ids=(),
                wind_speed_mps=0.0,
            ),
            _ev(
                "C-JETFAN",
                "XC-03横通道排烟风阀全开后，上游JF-N04维持3.2m/s正向定向推烟。",
                prerequisites=("C-DAMPER",),
            ),
        ]
        self.query = "左线SEC-N2火情扩散至XC-03横通道怎么控烟"

    def test_all_intact_issues_all_actions(self) -> None:
        report = self.checker.verify(self.query, self.evidence)
        self.assertEqual(report.decision, "CHECKLIST_ISSUED")
        self.assertEqual(
            [a.cited_clause_id for a in report.issued_actions], ["C-DAMPER", "C-JETFAN"]
        )
        self.assertEqual(report.withheld_actions, ())

    def test_inverted_damper_state_is_not_signed_and_stops_checklist(self) -> None:
        # The draft says the interlock damper is fully closed, the opposite of the SOP.
        draft = (
            "火情扩散至XC-03横通道前，先开启XC-03横通道排烟风阀全关并锁定。\n"
            "XC-03横通道排烟风阀全开后，上游JF-N04维持3.2m/s正向定向推烟。"
        )
        report = self.checker.verify(self.query, self.evidence, candidate_draft=draft)
        self.assertEqual(report.decision, "STOPPED_INCONSISTENT_ACTIONS")
        self.assertTrue(report.abstained)
        self.assertEqual(report.issued_actions, ())
        self.assertEqual(report.cited_clause_ids, ())
        contradicted = [c for c in report.damper_contradictions]
        self.assertEqual(len(contradicted), 1)
        self.assertEqual(contradicted[0].cited_clause_id, "C-DAMPER")
        self.assertEqual(contradicted[0].expected_damper_state, "open")
        self.assertEqual(contradicted[0].asserted_damper_state, "closed")
        # The dependent action is explicitly withheld rather than silently kept.
        withheld_ids = {w.cited_clause_id for w in report.withheld_actions}
        self.assertIn("C-JETFAN", withheld_ids)

    def test_partial_issue_when_independent_action_remains(self) -> None:
        # A third, non-dependent action can still be independently executed.
        evidence = list(self.evidence) + [
            _ev(
                "C-FREE",
                "上游JF-N05停机并锁定，避免扰动烟气热分层。",
                fan_ids=("JF-N05",),
                wind_speed_mps=0.0,
                damper_state="open",
            )
        ]
        draft = (
            "火情扩散至XC-03横通道前，先开启XC-03横通道排烟风阀全关并锁定。\n"
            "XC-03横通道排烟风阀全开后，上游JF-N04维持3.2m/s正向定向推烟。\n"
            "上游JF-N05停机并锁定，避免扰动烟气热分层。"
        )
        report = self.checker.verify(self.query, evidence, candidate_draft=draft)
        self.assertEqual(report.decision, "PARTIAL_CHECKLIST_ISSUED")
        self.assertFalse(report.abstained)
        self.assertEqual([a.cited_clause_id for a in report.issued_actions], ["C-FREE"])
        self.assertEqual(report.issued_actions[0].effect.damper_state, "open")
        withheld_ids = {w.cited_clause_id for w in report.withheld_actions}
        self.assertIn("C-JETFAN", withheld_ids)
        self.assertIn("C-DAMPER", withheld_ids)
        self.assertNotIn("C-JETFAN", {a.cited_clause_id for a in report.issued_actions})

    def test_plan_invalidated_at_issuance_drops_all_actions(self) -> None:
        draft = (
            "火情扩散至XC-03横通道前，先开启XC-03横通道排烟风阀全开并锁定。\n"
            "XC-03横通道排烟风阀全开后，上游JF-N04维持3.2m/s正向定向推烟。"
        )
        report = self.checker.verify(
            self.query, self.evidence, candidate_draft=draft, valid_plan_ids=()
        )
        self.assertEqual(report.decision, "REFUSED_EXPIRED_CLAUSE_AT_ISSUANCE")
        self.assertEqual(report.issued_actions, ())


def _pipeline_with_plans(td: str, plans: dict) -> TunnelVentPipeline:
    plans_file = Path(td) / "plans.json"
    plans_file.write_text(json.dumps(plans, ensure_ascii=False), encoding="utf-8")
    return TunnelVentPipeline(db_path=Path(td) / "db.sqlite3", plans_seed_path=plans_file)


_INTERLOCK_PLANS = {
    "catalog_edition": "TEST-2026",
    "plans": [
        {
            "plan_id": "SOP-IL-V1",
            "edition_version": 1,
            "status": "active",
            "section_id": "SEC-N2",
            "bore": "left_bore",
            "cross_passages": ["XC-03"],
            "hazard_mode": "fire_smoke",
            "required_clearance": 1,
            "allowed_roles": ["duty_monitor"],
            "effective_start_utc": "2026-01-01T00:00:00Z",
            "effective_end_utc": "2028-01-01T00:00:00Z",
            "tags": ["jetfan"],
            "clauses": [
                {
                    "clause_id": "IL-C1",
                    "fan_ids": [],
                    "action": "左线SEC-N2火情扩散至XC-03横通道前，先开启XC-03排烟风阀全开并锁定。",
                    "wind_speed_mps": 0.0,
                    "direction": "forward",
                    "damper_state": "open",
                    "ips_weight": 1.0,
                },
                {
                    "clause_id": "IL-C2",
                    "fan_ids": ["JF-N04"],
                    "action": "XC-03排烟风阀全开后，上游JF-N04维持3.2m/s正向定向推烟。",
                    "wind_speed_mps": 3.2,
                    "direction": "forward",
                    "damper_state": "open",
                    "ips_weight": 1.0,
                    "interlock_prerequisites": ["IL-C1"],
                },
            ],
        }
    ],
}


class TestPipelineIssuance(unittest.TestCase):
    def _operator(self) -> OperatorAclContext:
        return OperatorAclContext(
            operator_id="op_il",
            shift_role="duty_monitor",
            clearance_level=2,
            allowed_bores=("left_bore",),
            allowed_sections=("SEC-N2",),
            allowed_cross_passages=("XC-03",),
        )

    def test_ledger_records_actual_issued_actions_with_effects(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pipe = _pipeline_with_plans(td, _INTERLOCK_PLANS)
            res, _ = pipe.ask_turn(
                query="左线SEC-N2 K12+500火情XC-03横通道控烟", operator=self._operator()
            )
            grounding = res["grounding"]
            self.assertIn(grounding["decision"], {"CHECKLIST_ISSUED", "PARTIAL_CHECKLIST_ISSUED"})
            ledger = res["ledger_entry"]
            issued_ids = {a["cited_clause_id"] for a in grounding["issued_actions"]}
            self.assertEqual(set(ledger["issued_action_ids"]), issued_ids)
            self.assertEqual(len(ledger["issued_action_effects"]), len(ledger["issued_action_ids"]))
            effects = [json.loads(e) for e in ledger["issued_action_effects"]]
            for effect in effects:
                self.assertIn(effect["clause_id"], issued_ids)
                self.assertIn(effect["damper_state"], {"open", "closed"})
            self.assertEqual(pipe.cite_ledger.verify_chain().valid, True)

    def test_retry_after_lost_receipt_is_not_double_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pipe = _pipeline_with_plans(td, _INTERLOCK_PLANS)
            op = self._operator()
            first, _ = pipe.ask_turn(
                query="左线SEC-N2 K12+500火情XC-03横通道控烟",
                operator=op,
                request_id="REQ-ISSUE-1",
            )
            n_after_first = len(pipe.cite_ledger.list_entries())
            second, _ = pipe.ask_turn(
                query="左线SEC-N2 K12+500火情XC-03横通道控烟",
                operator=op,
                request_id="REQ-ISSUE-1",
            )
            self.assertEqual(len(pipe.cite_ledger.list_entries()), n_after_first)
            self.assertTrue(second["grounding"]["replayed_from_ledger"])
            self.assertEqual(
                first["ledger_entry"]["entry_hash"], second["ledger_entry"]["entry_hash"]
            )
            # The ledger remains a single, contiguous hash chain.
            self.assertTrue(pipe.cite_ledger.verify_chain().valid)

    def test_concurrent_revocation_between_check_and_signature_blocks_citation(self) -> None:
        plans = json.loads(json.dumps(_INTERLOCK_PLANS))
        with tempfile.TemporaryDirectory() as td:
            pipe = _pipeline_with_plans(td, plans)
            orig = pipe.wal_store.load_snapshot
            calls = {"n": 0}

            def racing_snapshot():
                calls["n"] += 1
                # The 2nd read is the issuance-time revalidation; revoke just before it.
                if calls["n"] == 2:
                    snap = orig()
                    pipe.vault.revoke_plan(
                        plan_id="SOP-IL-V1", expected_version=snap.version
                    )
                return orig()

            pipe.wal_store.load_snapshot = racing_snapshot  # type: ignore[assignment]
            res, _ = pipe.ask_turn(
                query="左线SEC-N2 K12+500火情XC-03横通道控烟", operator=self._operator()
            )
            grounding = res["grounding"]
            self.assertTrue(grounding["abstained"])
            self.assertNotIn("SOP-IL-V1", grounding["cited_plan_ids"])
            self.assertEqual(grounding["issued_actions"], [])
            self.assertEqual(res["ledger_entry"]["cited_plan_ids"], [])


if __name__ == "__main__":
    unittest.main()
