"""Public facade for SOP edition vault management and downstream cache invalidation."""

from .contracts import (
    EditionTransitionRequest,
    EditionTransitionResult,
    VaultInventorySnapshot,
)
from .service import VentEditionVaultService

__all__ = [
    "EditionTransitionRequest",
    "EditionTransitionResult",
    "VaultInventorySnapshot",
    "VentEditionVaultService",
]
