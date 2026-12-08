"""Data contracts for sentence-level citation grounding and Helmholtz OOD abstention."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class GroundingEvidenceItem:
    """Authorized, non-revoked clause evidence fed into grounding verification."""

    clause_id: str
    plan_id: str
    edition_version: int
    section_id: str
    bore: str
    action_text: str
    fan_ids: Tuple[str, ...]
    wind_speed_mps: float
    direction: str
    damper_state: str
    bm25_raw: float
    dense_raw: float
    rrf_score: float
    matched_terms: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OodAssessment:
    """Helmholtz free-energy and domain-alignment OOD abstention assessment."""

    is_ood: bool
    free_energy: float
    energy_threshold: float
    temperature: float
    max_calibrated_prob: float
    domain_overlap_ratio: float
    reason_code: str
    logits_used: Tuple[float, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "is_ood": self.is_ood,
            "free_energy": round(self.free_energy, 6),
            "energy_threshold": round(self.energy_threshold, 6),
            "temperature": round(self.temperature, 4),
            "max_calibrated_prob": round(self.max_calibrated_prob, 6),
            "domain_overlap_ratio": round(self.domain_overlap_ratio, 6),
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class GroundedSentence:
    """Verification outcome for a single disposal-checklist sentence."""

    sentence_index: int
    text: str
    grounded: bool
    cited_clause_id: Optional[str]
    cited_plan_id: Optional[str]
    cited_edition_version: Optional[int]
    lexical_overlap: float
    status_code: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "sentence_index": self.sentence_index,
            "text": self.text,
            "grounded": self.grounded,
            "cited_clause_id": self.cited_clause_id,
            "cited_plan_id": self.cited_plan_id,
            "cited_edition_version": self.cited_edition_version,
            "lexical_overlap": round(self.lexical_overlap, 4),
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class GroundingReport:
    """Final verified disposal checklist or abstention decision."""

    decision: str
    abstained: bool
    abstain_reason: Optional[str]
    checklist_sentences: Tuple[GroundedSentence, ...]
    rejected_sentences: Tuple[GroundedSentence, ...]
    cited_clause_ids: Tuple[str, ...]
    cited_plan_ids: Tuple[str, ...]
    grounding_coverage: float
    ood_assessment: OodAssessment
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "decision": self.decision,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "checklist_sentences": [s.to_dict() for s in self.checklist_sentences],
            "rejected_sentences": [s.to_dict() for s in self.rejected_sentences],
            "cited_clause_ids": list(self.cited_clause_ids),
            "cited_plan_ids": list(self.cited_plan_ids),
            "grounding_coverage": round(self.grounding_coverage, 4),
            "ood_assessment": self.ood_assessment.to_dict(),
        }
