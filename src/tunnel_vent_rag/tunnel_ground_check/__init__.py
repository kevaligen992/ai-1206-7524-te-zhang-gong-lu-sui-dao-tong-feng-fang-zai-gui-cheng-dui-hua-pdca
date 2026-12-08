"""Public facade for sentence-level citation grounding and Helmholtz free-energy OOD abstention."""

from .contracts import (
    GroundedSentence,
    GroundingEvidenceItem,
    GroundingReport,
    OodAssessment,
)
from .service import (
    TunnelGroundCheckService,
    compute_helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "GroundedSentence",
    "GroundingEvidenceItem",
    "GroundingReport",
    "OodAssessment",
    "TunnelGroundCheckService",
    "compute_helmholtz_free_energy",
    "shifted_logsumexp",
    "shifted_softmax",
]
