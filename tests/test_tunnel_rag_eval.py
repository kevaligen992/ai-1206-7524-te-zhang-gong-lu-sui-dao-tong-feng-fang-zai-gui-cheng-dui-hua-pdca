"""Unit tests for tunnel_rag_eval Recall@k, NDCG@k, MRR, and empty-bucket guards."""

import unittest

from tunnel_vent_rag.tunnel_rag_eval import EvalQueryCase, TunnelRagEvalService


class TestTunnelRagEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = TunnelRagEvalService()

    def test_perfect_ranking_yields_unit_metrics(self) -> None:
        cases = [
            EvalQueryCase("Q1", ("C1", "C2"), ("C1", "C2", "C3"), grounded_sentences=2, total_sentences=2),
            EvalQueryCase("Q2", ("C4",), ("C4", "C5"), grounded_sentences=1, total_sentences=1),
        ]
        report = self.evaluator.evaluate(cases, k=3)
        self.assertEqual(report.status_code, "OK")
        self.assertAlmostEqual(report.macro_recall_at_k, 1.0, places=6)
        self.assertAlmostEqual(report.macro_ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(report.mrr, 1.0, places=6)
        self.assertAlmostEqual(report.mean_grounding_coverage, 1.0, places=6)
        self.assertEqual(report.revoked_leak_rate, 0.0)

    def test_empty_relevant_set_and_empty_predictions_do_not_divide_by_zero(self) -> None:
        cases = [
            EvalQueryCase("Q-POS", ("C1",), ("C1",), grounded_sentences=1, total_sentences=1),
            EvalQueryCase("Q-EMPTY-REL", (), ("C2",), grounded_sentences=0, total_sentences=1),
            EvalQueryCase("Q-EMPTY-PRED", ("C3",), (), grounded_sentences=0, total_sentences=0),
        ]
        report = self.evaluator.evaluate(cases, k=5)
        self.assertEqual(report.status_code, "OK_WITH_EDGE_BUCKETS")
        self.assertEqual(report.empty_relevant_count, 1)
        self.assertEqual(report.empty_predictions_count, 1)
        self.assertEqual(report.per_query[1].bucket_code, "EMPTY_RELEVANT_SET")
        self.assertEqual(report.per_query[2].bucket_code, "EMPTY_PREDICTIONS")
        self.assertAlmostEqual(report.false_alarm_rate, 1.0, places=6)

    def test_all_negative_bucket_reports_explicit_status_without_nan(self) -> None:
        cases = [
            EvalQueryCase("NEG-1", (), (), grounded_sentences=0, total_sentences=0),
            EvalQueryCase("NEG-2", (), ("C9",), grounded_sentences=0, total_sentences=1),
        ]
        report = self.evaluator.evaluate(cases, k=5)
        self.assertEqual(report.status_code, "ALL_NEGATIVE_BUCKET")
        self.assertEqual(report.positive_cases, 0)
        self.assertEqual(report.macro_recall_at_k, 0.0)
        self.assertEqual(report.macro_ndcg_at_k, 0.0)
        self.assertAlmostEqual(report.false_alarm_rate, 0.5, places=6)

    def test_empty_cohort_returns_empty_cohort_code(self) -> None:
        report = self.evaluator.evaluate([], k=5)
        self.assertEqual(report.status_code, "EMPTY_COHORT")
        self.assertEqual(report.total_cases, 0)

    def test_partial_ranking_ndcg_and_leak_rates(self) -> None:
        cases = [
            EvalQueryCase("Q-PART", ("C2",), ("C1", "C2", "C3"), grounded_sentences=1, total_sentences=2, revoked_cited=1, acl_denied_cited=1),
        ]
        report = self.evaluator.evaluate(cases, k=3)
        self.assertAlmostEqual(report.macro_recall_at_k, 1.0, places=6)
        self.assertAlmostEqual(report.mrr, 0.5, places=6)
        self.assertAlmostEqual(report.revoked_leak_rate, 1.0, places=6)
        self.assertAlmostEqual(report.acl_leak_rate, 1.0, places=6)

    def test_non_positive_k_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluator.evaluate([], k=0)


if __name__ == "__main__":
    unittest.main()
