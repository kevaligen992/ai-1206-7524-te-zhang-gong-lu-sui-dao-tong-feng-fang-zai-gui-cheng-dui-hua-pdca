"""Unit tests for tunnel_ground_check sentence grounding and Helmholtz OOD abstention."""

import math
import unittest
from decimal import Decimal, getcontext

from tunnel_vent_rag.tunnel_ground_check import (
    GroundingEvidenceItem,
    TunnelGroundCheckService,
    compute_helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)


class TestTunnelGroundCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.checker = TunnelGroundCheckService()
        self.evidence = [
            GroundingEvidenceItem(
                clause_id="SOP-N2-FIRE-V3-C1",
                plan_id="SOP-N2-FIRE-V3",
                edition_version=3,
                section_id="SEC-N2",
                bore="left_bore",
                action_text="左线SEC-N2火情扩散至XC-03横通道附近时，上游JF-N04维持3.2m/s临界风速定向推烟，下游JF-N05停机。",
                fan_ids=("JF-N04", "JF-N05"),
                wind_speed_mps=3.2,
                direction="forward",
                damper_state="open",
                bm25_raw=8.5,
                dense_raw=0.72,
                rrf_score=0.032,
            )
        ]

    def test_shifted_logsumexp_extreme_500_matches_decimal_oracle(self) -> None:
        getcontext().prec = 50
        logits = [500.0, 498.5, -500.0]
        temp = 1.5
        val = shifted_logsumexp(logits, temperature=temp)
        self.assertTrue(math.isfinite(val))

        # 50-digit Decimal reference oracle
        max_u = Decimal("500") / Decimal("1.5")
        acc = sum(((Decimal(str(z)) / Decimal("1.5")) - max_u).exp() for z in logits)
        oracle = float(max_u + acc.ln())
        self.assertLess(abs(val - oracle), 1e-6)

        probs = shifted_softmax(logits, temperature=temp)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        fe = compute_helmholtz_free_energy(logits, temperature=temp)
        self.assertTrue(math.isfinite(fe))

    def test_in_distribution_grounded_draft_issues_checklist(self) -> None:
        report = self.checker.verify(
            query_text="左线SEC-N2火情扩散至XC-03横通道，JF-N04风速多少？",
            evidence_items=self.evidence,
        )
        self.assertFalse(report.abstained)
        self.assertEqual(report.decision, "CHECKLIST_ISSUED")
        self.assertEqual(report.cited_plan_ids, ("SOP-N2-FIRE-V3",))
        self.assertEqual(report.grounding_coverage, 1.0)

    def test_ungrounded_and_parameter_mismatch_sentences_are_rejected(self) -> None:
        draft = (
            "左线SEC-N2火情扩散至XC-03横通道附近时，上游JF-N04维持3.2m/s定向推烟。\n"
            "上游JF-N04以32.0m/s全功率反转抽排烟气。"
        )
        report = self.checker.verify(
            query_text="左线SEC-N2火情扩散至XC-03横通道，JF-N04怎么控制？",
            evidence_items=self.evidence,
            candidate_draft=draft,
        )
        self.assertEqual(report.decision, "CHECKLIST_ISSUED")
        self.assertEqual(len(report.checklist_sentences), 1)
        self.assertEqual(len(report.rejected_sentences), 1)
        self.assertIn(
            report.rejected_sentences[0].status_code,
            {"WIND_SPEED_MISMATCH", "DIRECTION_MISMATCH"},
        )
        self.assertAlmostEqual(report.grounding_coverage, 0.5)

    def test_ood_query_triggers_helmholtz_abstention(self) -> None:
        weak_evidence = [
            GroundingEvidenceItem(
                clause_id="SOP-N2-FIRE-V3-C1",
                plan_id="SOP-N2-FIRE-V3",
                edition_version=3,
                section_id="SEC-N2",
                bore="left_bore",
                action_text="左线SEC-N2火情扩散至XC-03横通道附近时，上游JF-N04维持3.2m/s临界风速定向推烟。",
                fan_ids=("JF-N04",),
                wind_speed_mps=3.2,
                direction="forward",
                damper_state="open",
                bm25_raw=0.0,
                dense_raw=-0.25,
                rrf_score=0.016,
            )
        ]
        report = self.checker.verify(
            query_text="月球基地核反应堆冷却液氦循环泵怎么调频？",
            evidence_items=weak_evidence,
        )
        self.assertTrue(report.abstained)
        self.assertEqual(report.decision, "REFUSED_OOD")
        self.assertTrue(report.ood_assessment.is_ood)
        self.assertEqual(report.cited_clause_ids, ())

    def test_empty_evidence_pool_abstains_safely(self) -> None:
        report = self.checker.verify("左线火灾控烟", [])
        self.assertTrue(report.abstained)
        self.assertEqual(report.decision, "REFUSED_OOD")
        self.assertEqual(report.ood_assessment.reason_code, "ABSTAIN_NO_CANDIDATE_EVIDENCE")

    def test_invalid_temperature_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            TunnelGroundCheckService(temperature=0.0)
        with self.assertRaises(ValueError):
            shifted_logsumexp([1.0, 2.0], temperature=-1.0)


if __name__ == "__main__":
    unittest.main()
