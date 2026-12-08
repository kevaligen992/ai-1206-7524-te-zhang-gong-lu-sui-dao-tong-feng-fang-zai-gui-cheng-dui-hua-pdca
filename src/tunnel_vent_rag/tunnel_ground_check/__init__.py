"""Public facade for sentence-level citation grounding and Helmholtz free-energy OOD abstention."""

from .contracts import (
    ActionEffect,
    ChecklistAction,
    DamperContradiction,
    GroundedSentence,
    GroundingEvidenceItem,
    GroundingReport,
    InterlockEdge,
    OodAssessment,
)
from .service import (
    TunnelGroundCheckService,
    compute_helmholtz_free_energy,
    detect_damper_state,
    normalize_damper_state,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "ActionEffect",
    "ChecklistAction",
    "DamperContradiction",
    "GroundedSentence",
    "GroundingEvidenceItem",
    "GroundingReport",
    "InterlockEdge",
    "OodAssessment",
    "TunnelGroundCheckService",
    "compute_helmholtz_free_energy",
    "detect_damper_state",
    "normalize_damper_state",
    "shifted_logsumexp",
    "shifted_softmax",
]
