"""Data contracts and UTC half-open interval helpers for smoke ventilation revision chains."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple


def parse_utc_epoch_seconds(ts_raw: str) -> int:
    """Parse an ISO-8601 timestamp with explicit UTC or offset into UTC integer seconds."""
    if not isinstance(ts_raw, str) or not ts_raw.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string.")
    normalized = ts_raw.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Timezone-naive timestamp is rejected: {ts_raw!r}")
    return int(dt.astimezone(timezone.utc).timestamp())


@dataclass(frozen=True)
class RevisionEditionNode:
    """Metadata node describing an SOP revision and its half-open UTC validity window."""

    plan_id: str
    edition_version: int
    status: str
    section_id: str
    bore: str
    hazard_mode: str
    effective_start_utc: str
    effective_end_utc: str
    supersedes_plan_id: Optional[str] = None
    superseded_by: Optional[str] = None

    def window_epochs(self) -> Tuple[int, int]:
        start_ep = parse_utc_epoch_seconds(self.effective_start_utc)
        end_ep = parse_utc_epoch_seconds(self.effective_end_utc)
        if end_ep <= start_ep:
            raise ValueError(
                f"Invalid half-open window [{self.effective_start_utc}, {self.effective_end_utc}) for {self.plan_id}"
            )
        return start_ep, end_ep

    def contains_epoch(self, query_epoch: int) -> bool:
        start_ep, end_ep = self.window_epochs()
        return start_ep <= query_epoch < end_ep


@dataclass(frozen=True)
class CycleDiagnostic:
    """Diagnostic detailing a broken cycle in the SOP revision-chain DAG."""

    cycle_path: Tuple[str, ...]
    broken_edge: Tuple[str, str]
    reason_code: str = "CYCLE_BROKEN"

    def to_dict(self) -> Dict[str, object]:
        return {
            "cycle_path": list(self.cycle_path),
            "broken_edge": list(self.broken_edge),
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class RevisionOverlapDiagnostic:
    """Diagnostic flagging overlapping UTC validity windows for active editions in the same scope."""

    scope_key: Tuple[str, str, str]
    first_plan_id: str
    second_plan_id: str
    overlap_start_utc: int
    overlap_end_utc: int
    reason_code: str = "WINDOW_OVERLAP"

    def to_dict(self) -> Dict[str, object]:
        return {
            "scope_key": list(self.scope_key),
            "first_plan_id": self.first_plan_id,
            "second_plan_id": self.second_plan_id,
            "overlap_start_utc": self.overlap_start_utc,
            "overlap_end_utc": self.overlap_end_utc,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class BlockedRevisionRecord:
    """Record of an SOP edition blocked due to revocation, supersession, or window bounds."""

    plan_id: str
    status: str
    reason_code: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "plan_id": self.plan_id,
            "status": self.status,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class RevisionResolveResult:
    """Resolved active SOP IDs along with blocked plans, broken cycles, and overlap flags."""

    config_hash: str
    query_epoch_utc: int
    valid_plan_ids: Tuple[str, ...]
    blocked_records: Tuple[BlockedRevisionRecord, ...]
    broken_cycles: Tuple[CycleDiagnostic, ...]
    overlaps: Tuple[RevisionOverlapDiagnostic, ...]
    topological_order: Tuple[str, ...]
    cache_hit: bool = False
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "config_hash": self.config_hash,
            "query_epoch_utc": self.query_epoch_utc,
            "valid_plan_ids": list(self.valid_plan_ids),
            "blocked_records": [b.to_dict() for b in self.blocked_records],
            "broken_cycles": [c.to_dict() for c in self.broken_cycles],
            "overlaps": [o.to_dict() for o in self.overlaps],
            "topological_order": list(self.topological_order),
            "cache_hit": self.cache_hit,
        }
