"""Data contracts for SHA-256 hash-chained ventilation citation and refusal audit ledger."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class CitationLedgerEntry:
    """Immutable hash-chained record of one retrieval/checklist or refusal event."""

    seq_no: int
    turn_id: str
    operator_id: str
    shift_role: str
    config_hash: str
    decision: str
    abstained: bool
    abstain_reason: str
    cited_plan_ids: Tuple[str, ...]
    cited_clause_ids: Tuple[str, ...]
    acl_denied_plan_ids: Tuple[str, ...]
    revoked_blocked_plan_ids: Tuple[str, ...]
    cited_revoked_count: int
    recorded_at_utc: str
    prev_hash: str
    entry_hash: str
    request_id: str = ""
    issued_action_ids: Tuple[str, ...] = ()
    issued_action_effects: Tuple[str, ...] = ()

    def canonical_payload(self) -> Dict[str, object]:
        return {
            "seq_no": self.seq_no,
            "turn_id": self.turn_id,
            "operator_id": self.operator_id,
            "shift_role": self.shift_role,
            "config_hash": self.config_hash,
            "decision": self.decision,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "cited_plan_ids": list(self.cited_plan_ids),
            "cited_clause_ids": list(self.cited_clause_ids),
            "acl_denied_plan_ids": list(self.acl_denied_plan_ids),
            "revoked_blocked_plan_ids": list(self.revoked_blocked_plan_ids),
            "cited_revoked_count": self.cited_revoked_count,
            "recorded_at_utc": self.recorded_at_utc,
            "prev_hash": self.prev_hash,
            "request_id": self.request_id,
            "issued_action_ids": list(self.issued_action_ids),
            "issued_action_effects": list(self.issued_action_effects),
        }

    def to_dict(self) -> Dict[str, object]:
        payload = self.canonical_payload()
        payload["entry_hash"] = self.entry_hash
        return payload


@dataclass(frozen=True)
class ChainVerificationResult:
    """Outcome of full SHA-256 hash-chain and zero-revoked-citation audit."""

    valid: bool
    entry_count: int
    head_hash: str
    broken_seq_no: int
    total_cited_revoked: int
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "valid": self.valid,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "broken_seq_no": self.broken_seq_no,
            "total_cited_revoked": self.total_cited_revoked,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LedgerSummarySnapshot:
    """Config-hash-keyed cached telemetry summary over the audit ledger."""

    config_hash: str
    total_entries: int
    issued_count: int
    refused_count: int
    partial_count: int
    total_acl_denied: int
    total_revoked_blocked: int
    total_cited_revoked: int
    cache_hit: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "config_hash": self.config_hash,
            "total_entries": self.total_entries,
            "issued_count": self.issued_count,
            "refused_count": self.refused_count,
            "partial_count": self.partial_count,
            "total_acl_denied": self.total_acl_denied,
            "total_revoked_blocked": self.total_revoked_blocked,
            "total_cited_revoked": self.total_cited_revoked,
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True)
class LedgerExportReceipt:
    """Receipt returned after atomic temp-file fsync + os.replace JSON export."""

    export_path: str
    bytes_written: int
    entry_count: int
    head_hash: str
    config_hash: str
    chain_valid: bool
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "export_path": self.export_path,
            "bytes_written": self.bytes_written,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "config_hash": self.config_hash,
            "chain_valid": self.chain_valid,
        }
