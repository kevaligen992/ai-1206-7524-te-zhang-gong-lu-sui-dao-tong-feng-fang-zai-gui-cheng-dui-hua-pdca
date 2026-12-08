"""SHA-256 hash-chained citation ledger, config_hash summary cache, and atomic export."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .contracts import (
    ChainVerificationResult,
    CitationLedgerEntry,
    LedgerExportReceipt,
    LedgerSummarySnapshot,
)

GENESIS_HASH = "0" * 64


def _compute_entry_hash(payload: Dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class JetfanCiteLedgerService:
    """Maintains an append-only SHA-256 hash-chained ledger of citation & refusal outcomes."""

    def __init__(self, initial_config_hash: str = "seed-init") -> None:
        self._active_config_hash = initial_config_hash
        self._entries: List[CitationLedgerEntry] = []
        self._request_index: Dict[str, CitationLedgerEntry] = {}
        self._summary_cache: Dict[Tuple[str, int], LedgerSummarySnapshot] = {}
        self._invalidations: int = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidations

    def invalidate_cache(self, new_config_hash: str) -> int:
        cleared = len(self._summary_cache)
        self._summary_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidations += 1
        return cleared

    def append_record(
        self,
        *,
        turn_id: str,
        operator_id: str,
        shift_role: str,
        decision: str,
        abstained: bool,
        abstain_reason: Optional[str] = None,
        cited_plan_ids: Sequence[str] = (),
        cited_clause_ids: Sequence[str] = (),
        acl_denied_plan_ids: Sequence[str] = (),
        revoked_blocked_plan_ids: Sequence[str] = (),
        config_hash: Optional[str] = None,
        recorded_at_utc: Optional[str] = None,
        request_id: Optional[str] = None,
        issued_action_ids: Sequence[str] = (),
        issued_action_effects: Sequence[str] = (),
    ) -> CitationLedgerEntry:
        if not turn_id or not operator_id:
            raise ValueError("turn_id and operator_id must be non-empty.")

        if request_id:
            existing = self._request_index.get(request_id)
            if existing is not None:
                # A retried issuance whose receipt was lost must not double-record the grant.
                return existing

        effective_hash = config_hash or self._active_config_hash
        if effective_hash != self._active_config_hash:
            self.invalidate_cache(effective_hash)

        seq_no = len(self._entries) + 1
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        ts = recorded_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        cited_plans_tuple = tuple(cited_plan_ids)
        blocked_set = set(revoked_blocked_plan_ids)
        cited_revoked = sum(1 for pid in cited_plans_tuple if pid in blocked_set)

        draft_payload: Dict[str, object] = {
            "seq_no": seq_no,
            "turn_id": turn_id,
            "operator_id": operator_id,
            "shift_role": shift_role,
            "config_hash": effective_hash,
            "decision": decision,
            "abstained": bool(abstained),
            "abstain_reason": abstain_reason or "",
            "cited_plan_ids": list(cited_plans_tuple),
            "cited_clause_ids": list(cited_clause_ids),
            "acl_denied_plan_ids": list(acl_denied_plan_ids),
            "revoked_blocked_plan_ids": list(revoked_blocked_plan_ids),
            "cited_revoked_count": cited_revoked,
            "recorded_at_utc": ts,
            "prev_hash": prev_hash,
            "request_id": request_id or "",
            "issued_action_ids": list(issued_action_ids),
            "issued_action_effects": list(issued_action_effects),
        }
        entry_hash = _compute_entry_hash(draft_payload)
        entry = CitationLedgerEntry(
            seq_no=seq_no,
            turn_id=turn_id,
            operator_id=operator_id,
            shift_role=shift_role,
            config_hash=effective_hash,
            decision=decision,
            abstained=bool(abstained),
            abstain_reason=abstain_reason or "",
            cited_plan_ids=cited_plans_tuple,
            cited_clause_ids=tuple(cited_clause_ids),
            acl_denied_plan_ids=tuple(acl_denied_plan_ids),
            revoked_blocked_plan_ids=tuple(revoked_blocked_plan_ids),
            cited_revoked_count=cited_revoked,
            recorded_at_utc=ts,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            request_id=request_id or "",
            issued_action_ids=tuple(issued_action_ids),
            issued_action_effects=tuple(issued_action_effects),
        )
        self._entries.append(entry)
        if request_id:
            self._request_index[request_id] = entry
        self._summary_cache.clear()
        return entry

    def find_by_request_id(self, request_id: str) -> Optional[CitationLedgerEntry]:
        """Return the previously committed entry for a retried request, if any."""
        return self._request_index.get(request_id)

    def list_entries(self) -> Tuple[CitationLedgerEntry, ...]:
        return tuple(self._entries)

    def summarize(self, config_hash: Optional[str] = None) -> LedgerSummarySnapshot:
        effective_hash = config_hash or self._active_config_hash
        if effective_hash != self._active_config_hash:
            self.invalidate_cache(effective_hash)

        key = (effective_hash, len(self._entries))
        cached = self._summary_cache.get(key)
        if cached is not None:
            return LedgerSummarySnapshot(
                config_hash=cached.config_hash,
                total_entries=cached.total_entries,
                issued_count=cached.issued_count,
                refused_count=cached.refused_count,
                partial_count=cached.partial_count,
                total_acl_denied=cached.total_acl_denied,
                total_revoked_blocked=cached.total_revoked_blocked,
                total_cited_revoked=cached.total_cited_revoked,
                cache_hit=True,
            )

        issued = sum(1 for e in self._entries if not e.abstained)
        refused = sum(1 for e in self._entries if e.abstained)
        partial = sum(1 for e in self._entries if e.decision == "PARTIAL_CHECKLIST_ISSUED")
        acl_denied = sum(len(e.acl_denied_plan_ids) for e in self._entries)
        revoked_blocked = sum(len(e.revoked_blocked_plan_ids) for e in self._entries)
        cited_revoked = sum(e.cited_revoked_count for e in self._entries)

        snapshot = LedgerSummarySnapshot(
            config_hash=effective_hash,
            total_entries=len(self._entries),
            issued_count=issued,
            refused_count=refused,
            partial_count=partial,
            total_acl_denied=acl_denied,
            total_revoked_blocked=revoked_blocked,
            total_cited_revoked=cited_revoked,
            cache_hit=False,
        )
        self._summary_cache[key] = snapshot
        return snapshot

    def verify_chain(
        self,
        entries: Optional[Sequence[CitationLedgerEntry]] = None,
    ) -> ChainVerificationResult:
        seq = list(entries if entries is not None else self._entries)
        if not seq:
            return ChainVerificationResult(
                valid=True,
                entry_count=0,
                head_hash=GENESIS_HASH,
                broken_seq_no=0,
                total_cited_revoked=0,
                reason="EMPTY_LEDGER",
            )

        expected_prev = GENESIS_HASH
        total_cited_revoked = 0
        for idx, entry in enumerate(seq, 1):
            if entry.seq_no != idx:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(seq),
                    head_hash=seq[-1].entry_hash,
                    broken_seq_no=idx,
                    total_cited_revoked=total_cited_revoked,
                    reason="SEQUENCE_GAP",
                )
            if entry.prev_hash != expected_prev:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(seq),
                    head_hash=seq[-1].entry_hash,
                    broken_seq_no=idx,
                    total_cited_revoked=total_cited_revoked,
                    reason="PREV_HASH_MISMATCH",
                )
            recomputed = _compute_entry_hash(entry.canonical_payload())
            if entry.entry_hash != recomputed:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(seq),
                    head_hash=seq[-1].entry_hash,
                    broken_seq_no=idx,
                    total_cited_revoked=total_cited_revoked,
                    reason="ENTRY_HASH_TAMPERED",
                )
            total_cited_revoked += entry.cited_revoked_count
            expected_prev = entry.entry_hash

        return ChainVerificationResult(
            valid=True,
            entry_count=len(seq),
            head_hash=seq[-1].entry_hash,
            broken_seq_no=0,
            total_cited_revoked=total_cited_revoked,
            reason="CHAIN_INTACT",
        )

    def export_json_atomic(self, target_path: str | os.PathLike[str]) -> LedgerExportReceipt:
        dest = Path(target_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        verification = self.verify_chain()
        summary = self.summarize()
        payload = {
            "config_hash": self._active_config_hash,
            "verification": verification.to_dict(),
            "summary": summary.to_dict(),
            "entries": [e.to_dict() for e in self._entries],
        }
        serialized = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(prefix=".ledger_tmp_", suffix=".json", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return LedgerExportReceipt(
            export_path=str(dest),
            bytes_written=len(serialized),
            entry_count=len(self._entries),
            head_hash=verification.head_hash,
            config_hash=self._active_config_hash,
            chain_valid=verification.valid,
        )
