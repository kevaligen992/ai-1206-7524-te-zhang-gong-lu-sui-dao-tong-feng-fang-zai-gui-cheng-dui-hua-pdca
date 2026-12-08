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
    cross_passages: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    interlock_prerequisites: Tuple[str, ...] = ()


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
    asserted_damper_state: Optional[str] = None
    expected_damper_state: Optional[str] = None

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
            "asserted_damper_state": self.asserted_damper_state,
            "expected_damper_state": self.expected_damper_state,
        }


@dataclass(frozen=True)
class ActionEffect:
    """Machine-interpretable effect of one checklist action (fan/speed/damper state)."""

    clause_id: str
    plan_id: str
    edition_version: int
    fan_ids: Tuple[str, ...]
    wind_speed_mps: float
    direction: str
    damper_state: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "clause_id": self.clause_id,
            "plan_id": self.plan_id,
            "edition_version": self.edition_version,
            "fan_ids": list(self.fan_ids),
            "wind_speed_mps": self.wind_speed_mps,
            "direction": self.direction,
            "damper_state": self.damper_state,
        }


@dataclass(frozen=True)
class InterlockEdge:
    """A prerequisite relation where one action requires another action to remain issued."""

    dependent_clause_id: str
    prerequisite_clause_id: str
    reason_code: str = "DAMPER_FAN_INTERLOCK"

    def to_dict(self) -> Dict[str, object]:
        return {
            "dependent_clause_id": self.dependent_clause_id,
            "prerequisite_clause_id": self.prerequisite_clause_id,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class DamperContradiction:
    """A draft sentence that asserts a damper state opposite to the cited SOP clause."""

    sentence_index: int
    text: str
    cited_clause_id: Optional[str]
    expected_damper_state: Optional[str]
    asserted_damper_state: str
    status_code: str = "DAMPER_STATE_CONTRADICTION"

    def to_dict(self) -> Dict[str, object]:
        return {
            "sentence_index": self.sentence_index,
            "text": self.text,
            "cited_clause_id": self.cited_clause_id,
            "expected_damper_state": self.expected_damper_state,
            "asserted_damper_state": self.asserted_damper_state,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class ChecklistAction:
    """Independently executable action emitted on the signed disposal checklist."""

    action_index: int
    statement: str
    cited_clause_id: str
    cited_plan_id: str
    cited_edition_version: int
    effect: ActionEffect
    prerequisite_clause_ids: Tuple[str, ...] = ()
    prerequisite_plan_ids: Tuple[str, ...] = ()
    withheld_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "action_index": self.action_index,
            "statement": self.statement,
            "cited_clause_id": self.cited_clause_id,
            "cited_plan_id": self.cited_plan_id,
            "cited_edition_version": self.cited_edition_version,
            "effect": self.effect.to_dict(),
            "prerequisite_clause_ids": list(self.prerequisite_clause_ids),
            "prerequisite_plan_ids": list(self.prerequisite_plan_ids),
            "withheld_reason": self.withheld_reason,
        }


@dataclass(frozen=True)
class GroundingReport:
    """Final verified disposal checklist, partial issuance, or full abstention decision.

    ``decision`` is one of ``CHECKLIST_ISSUED`` (all verified actions signed),
    ``PARTIAL_CHECKLIST_ISSUED`` (only the interlock-closed subset is signed),
    ``STOPPED_INCONSISTENT_ACTIONS`` (no action could be safely signed), or a
    ``REFUSED_*`` abstention code.
    """

    decision: str
    abstained: bool
    abstain_reason: Optional[str]
    checklist_sentences: Tuple[GroundedSentence, ...]
    rejected_sentences: Tuple[GroundedSentence, ...]
    cited_clause_ids: Tuple[str, ...]
    cited_plan_ids: Tuple[str, ...]
    grounding_coverage: float
    ood_assessment: OodAssessment
    issued_actions: Tuple[ChecklistAction, ...] = ()
    withheld_actions: Tuple[ChecklistAction, ...] = ()
    interlock_edges: Tuple[InterlockEdge, ...] = ()
    damper_contradictions: Tuple[DamperContradiction, ...] = ()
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
            "issued_actions": [a.to_dict() for a in self.issued_actions],
            "withheld_actions": [a.to_dict() for a in self.withheld_actions],
            "interlock_edges": [e.to_dict() for e in self.interlock_edges],
            "damper_contradictions": [c.to_dict() for c in self.damper_contradictions],
            "metadata": dict(self.metadata),
            "ood_assessment": self.ood_assessment.to_dict(),
        }
