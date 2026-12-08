"""Public facade for SOP revision-chain DAG cycle breaking and half-open validity resolution."""

from .contracts import (
    BlockedRevisionRecord,
    CycleDiagnostic,
    RevisionEditionNode,
    RevisionOverlapDiagnostic,
    RevisionResolveResult,
    parse_utc_epoch_seconds,
)
from .service import SmokeRevResolverService

__all__ = [
    "BlockedRevisionRecord",
    "CycleDiagnostic",
    "RevisionEditionNode",
    "RevisionOverlapDiagnostic",
    "RevisionResolveResult",
    "SmokeRevResolverService",
    "parse_utc_epoch_seconds",
]
