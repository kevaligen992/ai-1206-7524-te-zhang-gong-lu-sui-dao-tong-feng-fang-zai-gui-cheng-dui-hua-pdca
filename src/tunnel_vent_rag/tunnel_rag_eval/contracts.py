"""Data contracts for offline tunnel ventilation RAG evaluation and edge-bucket reporting."""

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class EvalQueryCase:
    """Single offline benchmark case for retrieval, grounding, and safety compliance."""

    query_id: str
    relevant_clause_ids: Tuple[str, ...]
    predicted_clause_ids: Tuple[str, ...]
    grounded_sentences: int = 0
    total_sentences: int = 0
    revoked_cited: int = 0
    acl_denied_cited: int = 0

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "EvalQueryCase":
        return cls(
            query_id=str(payload["query_id"]),
            relevant_clause_ids=tuple(str(x) for x in (payload.get("relevant_clause_ids") or ())),
            predicted_clause_ids=tuple(str(x) for x in (payload.get("predicted_clause_ids") or ())),
            grounded_sentences=int(payload.get("grounded_sentences", 0)),
            total_sentences=int(payload.get("total_sentences", 0)),
            revoked_cited=int(payload.get("revoked_cited", 0)),
            acl_denied_cited=int(payload.get("acl_denied_cited", 0)),
        )


@dataclass(frozen=True)
class EvalQueryOutcome:
    """Per-query offline evaluation metrics and bucket classification code."""

    query_id: str
    bucket_code: str
    recall_at_k: float
    ndcg_at_k: float
    reciprocal_rank: float
    grounding_coverage: float
    revoked_leak_flag: bool
    acl_leak_flag: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "query_id": self.query_id,
            "bucket_code": self.bucket_code,
            "recall_at_k": round(self.recall_at_k, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "reciprocal_rank": round(self.reciprocal_rank, 6),
            "grounding_coverage": round(self.grounding_coverage, 6),
            "revoked_leak_flag": self.revoked_leak_flag,
            "acl_leak_flag": self.acl_leak_flag,
        }


@dataclass(frozen=True)
class EvalSummaryReport:
    """Aggregate offline evaluation summary with safe empty-bucket diagnostics."""

    k: int
    status_code: str
    total_cases: int
    positive_cases: int
    empty_relevant_count: int
    empty_predictions_count: int
    macro_recall_at_k: float
    macro_ndcg_at_k: float
    mrr: float
    mean_grounding_coverage: float
    revoked_leak_rate: float
    acl_leak_rate: float
    false_alarm_rate: float
    per_query: Tuple[EvalQueryOutcome, ...]
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "k": self.k,
            "status_code": self.status_code,
            "total_cases": self.total_cases,
            "positive_cases": self.positive_cases,
            "empty_relevant_count": self.empty_relevant_count,
            "empty_predictions_count": self.empty_predictions_count,
            "macro_recall_at_k": round(self.macro_recall_at_k, 6),
            "macro_ndcg_at_k": round(self.macro_ndcg_at_k, 6),
            "mrr": round(self.mrr, 6),
            "mean_grounding_coverage": round(self.mean_grounding_coverage, 6),
            "revoked_leak_rate": round(self.revoked_leak_rate, 6),
            "acl_leak_rate": round(self.acl_leak_rate, 6),
            "false_alarm_rate": round(self.false_alarm_rate, 6),
            "per_query": [q.to_dict() for q in self.per_query],
        }
