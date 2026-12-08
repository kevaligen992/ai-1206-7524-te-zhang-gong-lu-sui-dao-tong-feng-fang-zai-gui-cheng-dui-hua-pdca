"""Public facade for offline RAG retrieval and grounding evaluation with empty-bucket guards."""

from .contracts import (
    EvalQueryCase,
    EvalQueryOutcome,
    EvalSummaryReport,
)
from .service import TunnelRagEvalService

__all__ = [
    "EvalQueryCase",
    "EvalQueryOutcome",
    "EvalSummaryReport",
    "TunnelRagEvalService",
]
