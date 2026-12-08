"""SOP edition vault service managing WAL mutations and downstream cache invalidation."""

from typing import Dict, List, Optional, Tuple

from ..jetfan_cite_ledger.service import JetfanCiteLedgerService
from ..section_acl_pruner.service import SectionAclPrunerService
from ..smoke_rev_resolver.service import SmokeRevResolverService
from ..vent_wal_store import VentWalStore, WalStoreSnapshot
from .contracts import (
    EditionTransitionRequest,
    EditionTransitionResult,
    VaultInventorySnapshot,
)


class VentEditionVaultService:
    """Coordinates SQLite WAL optimistic-lock writes and invalidates downstream caches."""

    def __init__(
        self,
        wal_store: VentWalStore,
        acl_pruner: Optional[SectionAclPrunerService] = None,
        rev_resolver: Optional[SmokeRevResolverService] = None,
        cite_ledger: Optional[JetfanCiteLedgerService] = None,
    ) -> None:
        self._store = wal_store
        self._acl_pruner = acl_pruner
        self._rev_resolver = rev_resolver
        self._cite_ledger = cite_ledger

    def bind_downstream_caches(
        self,
        acl_pruner: SectionAclPrunerService,
        rev_resolver: SmokeRevResolverService,
        cite_ledger: JetfanCiteLedgerService,
    ) -> None:
        self._acl_pruner = acl_pruner
        self._rev_resolver = rev_resolver
        self._cite_ledger = cite_ledger

    def current_snapshot(self) -> WalStoreSnapshot:
        return self._store.load_snapshot()

    def inventory(self) -> VaultInventorySnapshot:
        snap = self._store.load_snapshot()
        active: List[str] = []
        superseded: List[str] = []
        revoked: List[str] = []
        for ed in snap.editions:
            pid = str(ed.get("plan_id", ""))
            st = str(ed.get("status", "")).lower()
            if st == "active":
                active.append(pid)
            elif st == "superseded":
                superseded.append(pid)
            elif st == "revoked":
                revoked.append(pid)

        return VaultInventorySnapshot(
            version=snap.version,
            config_hash=snap.config_hash,
            active_plan_ids=tuple(active),
            superseded_plan_ids=tuple(superseded),
            revoked_plan_ids=tuple(revoked),
            degraded_fallback=snap.degraded_fallback,
            fallback_reason=snap.fallback_reason,
            effective_db_path=snap.effective_db_path,
            total_editions=len(snap.editions),
        )

    def transition(self, request: EditionTransitionRequest) -> EditionTransitionResult:
        before = self._store.load_snapshot()
        after = self._store.apply_edition_transition(
            expected_version=request.expected_version,
            action=request.action,
            plan_id=request.plan_id,
            plan_payload=request.plan_payload,
            supersedes_plan_id=request.supersedes_plan_id,
        )
        invalidated = self._broadcast_invalidation(after.config_hash)
        return EditionTransitionResult(
            action=request.action.strip().lower(),
            plan_id=request.plan_id,
            previous_version=before.version,
            new_version=after.version,
            previous_config_hash=before.config_hash,
            new_config_hash=after.config_hash,
            invalidated_targets=invalidated,
            degraded_fallback=after.degraded_fallback,
            fallback_reason=after.fallback_reason,
            effective_db_path=after.effective_db_path,
        )

    def publish_plan(
        self,
        *,
        plan_id: str,
        expected_version: int,
        plan_payload: Dict[str, object],
    ) -> EditionTransitionResult:
        return self.transition(
            EditionTransitionRequest(
                action="publish",
                plan_id=plan_id,
                expected_version=expected_version,
                plan_payload=plan_payload,
            )
        )

    def supersede_plan(
        self,
        *,
        new_plan_id: str,
        supersedes_plan_id: str,
        expected_version: int,
        plan_payload: Dict[str, object],
    ) -> EditionTransitionResult:
        return self.transition(
            EditionTransitionRequest(
                action="supersede",
                plan_id=new_plan_id,
                expected_version=expected_version,
                plan_payload=plan_payload,
                supersedes_plan_id=supersedes_plan_id,
            )
        )

    def revoke_plan(
        self,
        *,
        plan_id: str,
        expected_version: int,
    ) -> EditionTransitionResult:
        return self.transition(
            EditionTransitionRequest(
                action="revoke",
                plan_id=plan_id,
                expected_version=expected_version,
            )
        )

    def list_audit_events(self) -> List[Dict[str, object]]:
        return self._store.list_events()

    def _broadcast_invalidation(self, new_config_hash: str) -> Tuple[str, ...]:
        targets: List[str] = []
        if self._acl_pruner is not None:
            self._acl_pruner.invalidate_cache(new_config_hash)
            targets.append("section_acl_pruner")
        if self._rev_resolver is not None:
            self._rev_resolver.invalidate_cache(new_config_hash)
            targets.append("smoke_rev_resolver")
        if self._cite_ledger is not None:
            self._cite_ledger.invalidate_cache(new_config_hash)
            targets.append("jetfan_cite_ledger")
        return tuple(targets)
