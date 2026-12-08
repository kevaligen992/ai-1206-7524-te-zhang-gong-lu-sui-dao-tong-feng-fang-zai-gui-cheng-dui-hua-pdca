"""Offline retrieval & grounding evaluator with zero-division and empty-bucket guards."""

import math
from typing import Iterable, List, Sequence

from .contracts import (
    EvalQueryCase,
    EvalQueryOutcome,
    EvalSummaryReport,
)


def _compute_dcg(hits: Sequence[bool]) -> float:
    dcg = 0.0
    for rank_idx, is_rel in enumerate(hits, 1):
        if is_rel:
            dcg += 1.0 / math.log2(rank_idx + 1.0)
    return dcg


class TunnelRagEvalService:
    """Computes Recall@k, NDCG@k, MRR, grounding coverage, and leak rates safely."""

    def evaluate(
        self,
        cases: Iterable[EvalQueryCase],
        k: int = 5,
    ) -> EvalSummaryReport:
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        case_list = list(cases)
        if not case_list:
            return EvalSummaryReport(
                k=k,
                status_code="EMPTY_COHORT",
                total_cases=0,
                positive_cases=0,
                empty_relevant_count=0,
                empty_predictions_count=0,
                macro_recall_at_k=0.0,
                macro_ndcg_at_k=0.0,
                mrr=0.0,
                mean_grounding_coverage=0.0,
                revoked_leak_rate=0.0,
                acl_leak_rate=0.0,
                false_alarm_rate=0.0,
                per_query=(),
            )

        outcomes: List[EvalQueryOutcome] = []
        empty_rel_count = 0
        empty_pred_count = 0
        positive_outcomes: List[EvalQueryOutcome] = []
        negative_false_alarms = 0

        for case in case_list:
            rel_set = set(case.relevant_clause_ids)
            preds_at_k = list(dict.fromkeys(case.predicted_clause_ids))[:k]
            grounding_cov = (
                case.grounded_sentences / case.total_sentences
                if case.total_sentences > 0
                else 0.0
            )
            rev_leak = case.revoked_cited > 0
            acl_leak = case.acl_denied_cited > 0

            if not rel_set and not preds_at_k:
                empty_rel_count += 1
                empty_pred_count += 1
                outcomes.append(
                    EvalQueryOutcome(
                        query_id=case.query_id,
                        bucket_code="EMPTY_RELEVANT_AND_PREDICTIONS",
                        recall_at_k=0.0,
                        ndcg_at_k=0.0,
                        reciprocal_rank=0.0,
                        grounding_coverage=grounding_cov,
                        revoked_leak_flag=rev_leak,
                        acl_leak_flag=acl_leak,
                    )
                )
                continue

            if not rel_set:
                empty_rel_count += 1
                negative_false_alarms += 1
                outcomes.append(
                    EvalQueryOutcome(
                        query_id=case.query_id,
                        bucket_code="EMPTY_RELEVANT_SET",
                        recall_at_k=0.0,
                        ndcg_at_k=0.0,
                        reciprocal_rank=0.0,
                        grounding_coverage=grounding_cov,
                        revoked_leak_flag=rev_leak,
                        acl_leak_flag=acl_leak,
                    )
                )
                continue

            if not preds_at_k:
                empty_pred_count += 1
                outcome = EvalQueryOutcome(
                    query_id=case.query_id,
                    bucket_code="EMPTY_PREDICTIONS",
                    recall_at_k=0.0,
                    ndcg_at_k=0.0,
                    reciprocal_rank=0.0,
                    grounding_coverage=0.0,
                    revoked_leak_flag=rev_leak,
                    acl_leak_flag=acl_leak,
                )
                outcomes.append(outcome)
                positive_outcomes.append(outcome)
                continue

            hits = [cid in rel_set for cid in preds_at_k]
            hit_count = sum(1 for flag in hits if flag)
            recall = hit_count / len(rel_set)

            dcg = _compute_dcg(hits)
            ideal_len = min(len(rel_set), k)
            idcg = _compute_dcg([True] * ideal_len)
            ndcg = dcg / idcg if idcg > 0.0 else 0.0

            rr = 0.0
            for idx, flag in enumerate(hits, 1):
                if flag:
                    rr = 1.0 / idx
                    break

            outcome = EvalQueryOutcome(
                query_id=case.query_id,
                bucket_code="OK",
                recall_at_k=recall,
                ndcg_at_k=ndcg,
                reciprocal_rank=rr,
                grounding_coverage=grounding_cov,
                revoked_leak_flag=rev_leak,
                acl_leak_flag=acl_leak,
            )
            outcomes.append(outcome)
            positive_outcomes.append(outcome)

        total_cases = len(case_list)
        pos_count = len(positive_outcomes)

        if pos_count == 0:
            status_code = "ALL_NEGATIVE_BUCKET"
            macro_recall = 0.0
            macro_ndcg = 0.0
            mrr = 0.0
        else:
            status_code = "OK" if empty_rel_count == 0 and empty_pred_count == 0 else "OK_WITH_EDGE_BUCKETS"
            macro_recall = sum(o.recall_at_k for o in positive_outcomes) / pos_count
            macro_ndcg = sum(o.ndcg_at_k for o in positive_outcomes) / pos_count
            mrr = sum(o.reciprocal_rank for o in positive_outcomes) / pos_count

        with_sentences = [c for c, o in zip(case_list, outcomes) if c.total_sentences > 0]
        mean_grounding = (
            sum(
                c.grounded_sentences / c.total_sentences
                for c in with_sentences
            ) / len(with_sentences)
            if with_sentences
            else 0.0
        )
        revoked_leak_rate = sum(1 for o in outcomes if o.revoked_leak_flag) / total_cases
        acl_leak_rate = sum(1 for o in outcomes if o.acl_leak_flag) / total_cases
        false_alarm_rate = (
            negative_false_alarms / empty_rel_count
            if empty_rel_count > 0
            else 0.0
        )

        return EvalSummaryReport(
            k=k,
            status_code=status_code,
            total_cases=total_cases,
            positive_cases=pos_count,
            empty_relevant_count=empty_rel_count,
            empty_predictions_count=empty_pred_count,
            macro_recall_at_k=macro_recall,
            macro_ndcg_at_k=macro_ndcg,
            mrr=mrr,
            mean_grounding_coverage=mean_grounding,
            revoked_leak_rate=revoked_leak_rate,
            acl_leak_rate=acl_leak_rate,
            false_alarm_rate=false_alarm_rate,
            per_query=tuple(outcomes),
        )
