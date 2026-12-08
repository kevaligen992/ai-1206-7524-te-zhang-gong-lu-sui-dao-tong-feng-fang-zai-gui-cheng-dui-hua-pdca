"""Data contracts for hybrid sparse/dense ventilation clause retrieval and RRF fusion."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class ClauseCandidate:
    """Authorized, non-revoked SOP clause eligible for hybrid retrieval scoring."""

    clause_id: str
    plan_id: str
    edition_version: int
    section_id: str
    bore: str
    hazard_mode: str
    action_text: str
    fan_ids: Tuple[str, ...] = ()
    cross_passages: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    wind_speed_mps: float = 0.0
    direction: str = "forward"
    damper_state: str = "open"
    ips_weight: float = 1.0
    interlock_prerequisites: Tuple[str, ...] = ()

    def full_searchable_text(self) -> str:
        parts = [
            self.clause_id,
            self.plan_id,
            self.section_id,
            self.bore,
            self.hazard_mode,
            *self.fan_ids,
            *self.cross_passages,
            *self.tags,
            self.direction,
            self.damper_state,
            self.action_text,
        ]
        return " ".join(p for p in parts if p)


@dataclass(frozen=True)
class FuseQuerySpec:
    """Normalized query terms and structural hints for hybrid clause fusion."""

    query_text: str
    search_terms: Tuple[str, ...]
    target_bore: Optional[str] = None
    target_section: Optional[str] = None
    target_hazard: Optional[str] = None
    target_fan_ids: Tuple[str, ...] = ()
    target_cross_passages: Tuple[str, ...] = ()
    top_k: int = 5
    rrf_k: int = 60
    sparse_weight: float = 1.0
    dense_weight: float = 1.0
    sparse_scale: float = 1.0
    dense_scale: float = 1.0


@dataclass(frozen=True)
class FusedClauseHit:
    """Ranked SOP clause produced by scaling-invariant Reciprocal Rank Fusion."""

    clause_id: str
    plan_id: str
    edition_version: int
    section_id: str
    bore: str
    hazard_mode: str
    action_text: str
    fan_ids: Tuple[str, ...]
    wind_speed_mps: float
    direction: str
    damper_state: str
    bm25_raw: float
    dense_raw: float
    sparse_rank: int
    dense_rank: int
    rrf_score: float
    ips_debiased_score: float
    matched_terms: Tuple[str, ...] = ()
    cross_passages: Tuple[str, ...] = ()
    interlock_prerequisites: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "clause_id": self.clause_id,
            "plan_id": self.plan_id,
            "edition_version": self.edition_version,
            "section_id": self.section_id,
            "bore": self.bore,
            "hazard_mode": self.hazard_mode,
            "action_text": self.action_text,
            "fan_ids": list(self.fan_ids),
            "wind_speed_mps": self.wind_speed_mps,
            "direction": self.direction,
            "damper_state": self.damper_state,
            "bm25_raw": round(self.bm25_raw, 6),
            "dense_raw": round(self.dense_raw, 6),
            "sparse_rank": self.sparse_rank,
            "dense_rank": self.dense_rank,
            "rrf_score": round(self.rrf_score, 8),
            "ips_debiased_score": round(self.ips_debiased_score, 8),
            "matched_terms": list(self.matched_terms),
            "cross_passages": list(self.cross_passages),
            "interlock_prerequisites": list(self.interlock_prerequisites),
        }


@dataclass(frozen=True)
class FuseResult:
    """Output bundle from hybrid BM25 + dense RRF clause retrieval."""

    hits: Tuple[FusedClauseHit, ...]
    candidate_pool_size: int
    rrf_k: int
    sparse_scale: float
    dense_scale: float
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "candidate_pool_size": self.candidate_pool_size,
            "rrf_k": self.rrf_k,
            "sparse_scale": self.sparse_scale,
            "dense_scale": self.dense_scale,
            "hits": [h.to_dict() for h in self.hits],
        }
