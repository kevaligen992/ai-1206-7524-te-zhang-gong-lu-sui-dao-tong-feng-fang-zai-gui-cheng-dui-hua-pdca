"""Public facade for BM25 + dense clause retrieval and RRF rank fusion."""

from .contracts import (
    ClauseCandidate,
    FusedClauseHit,
    FuseQuerySpec,
    FuseResult,
)
from .service import VentClauseFuserService

__all__ = [
    "ClauseCandidate",
    "FuseQuerySpec",
    "FuseResult",
    "FusedClauseHit",
    "VentClauseFuserService",
]
