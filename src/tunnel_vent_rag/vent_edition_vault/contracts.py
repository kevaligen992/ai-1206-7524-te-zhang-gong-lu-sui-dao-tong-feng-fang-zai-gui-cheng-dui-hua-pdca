"""Data contracts for SOP edition lifecycle transitions and cache invalidation broadcasts."""

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class EditionTransitionRequest:
    """Optimistic-locked SOP lifecycle mutation request."""

    action: str
    plan_id: str
    expected_version: int
    plan_payload: Optional[Mapping[str, object]] = None
    supersedes_plan_id: Optional[str] = None


@dataclass(frozen=True)
class EditionTransitionResult:
    """Outcome of an edition transition including new config_hash and invalidated caches."""

    action: str
    plan_id: str
    previous_version: int
    new_version: int
    previous_config_hash: str
    new_config_hash: str
    invalidated_targets: Tuple[str, ...]
    degraded_fallback: bool
    fallback_reason: Optional[str]
    effective_db_path: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "action": self.action,
            "plan_id": self.plan_id,
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "previous_config_hash": self.previous_config_hash,
            "new_config_hash": self.new_config_hash,
            "invalidated_targets": list(self.invalidated_targets),
            "degraded_fallback": self.degraded_fallback,
            "fallback_reason": self.fallback_reason,
            "effective_db_path": self.effective_db_path,
        }


@dataclass(frozen=True)
class VaultInventorySnapshot:
    """Read-only inventory of current SOP editions and store diagnostics."""

    version: int
    config_hash: str
    active_plan_ids: Tuple[str, ...]
    superseded_plan_ids: Tuple[str, ...]
    revoked_plan_ids: Tuple[str, ...]
    degraded_fallback: bool
    fallback_reason: Optional[str]
    effective_db_path: str
    total_editions: int
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "active_plan_ids": list(self.active_plan_ids),
            "superseded_plan_ids": list(self.superseded_plan_ids),
            "revoked_plan_ids": list(self.revoked_plan_ids),
            "degraded_fallback": self.degraded_fallback,
            "fallback_reason": self.fallback_reason,
            "effective_db_path": self.effective_db_path,
            "total_editions": self.total_editions,
        }
