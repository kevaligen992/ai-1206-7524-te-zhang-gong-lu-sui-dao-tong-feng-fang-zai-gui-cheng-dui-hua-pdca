"""End-to-end orchestration pipeline wiring all eight tunnel ventilation RAG subsystems."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .jetfan_cite_ledger import CitationLedgerEntry, JetfanCiteLedgerService, LedgerExportReceipt
from .jetfan_dialog_lexer import DialogContext, JetfanDialogLexerService, LexedDialogTurn
from .section_acl_pruner import (
    AclPolicyConfig,
    OperatorAclContext,
    PlanAclDescriptor,
    SectionAclPrunerService,
)
from .smoke_rev_resolver import RevisionEditionNode, SmokeRevResolverService
from .tunnel_ground_check import GroundingEvidenceItem, TunnelGroundCheckService
from .tunnel_rag_eval import EvalQueryCase, EvalSummaryReport, TunnelRagEvalService
from .vent_clause_fuser import ClauseCandidate, FuseQuerySpec, VentClauseFuserService
from .vent_edition_vault import (
    EditionTransitionRequest,
    EditionTransitionResult,
    VentEditionVaultService,
)
from .vent_wal_store import VentWalStore, WalStoreSnapshot


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_paths() -> Tuple[Path, Path]:
    root = _project_root()
    return (
        root / "configs" / "tunnel_acl_policy.json",
        root / "configs" / "vent_plans_seed.json",
    )


def default_sample_paths() -> Tuple[Path, Path, Path]:
    root = _project_root()
    return (
        root / "sample_data" / "dirty_operator_turns.json",
        root / "sample_data" / "mixed_edition_chains.json",
        root / "sample_data" / "vent_eval_cases.json",
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_action_effect(action: object) -> str:
    """Serialize the effective fan/speed/damper tuple of a signed action for the ledger."""
    effect = action.effect  # type: ignore[attr-defined]
    return json.dumps(
        {
            "clause_id": effect.clause_id,
            "plan_id": effect.plan_id,
            "edition_version": effect.edition_version,
            "fan_ids": list(effect.fan_ids),
            "wind_speed_mps": effect.wind_speed_mps,
            "direction": effect.direction,
            "damper_state": effect.damper_state,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


class TunnelVentPipeline:
    """Coordinates lexing, pre-retrieval ACL pruning, revision filtering, RRF fusion, grounding, and ledgering."""

    def __init__(
        self,
        db_path: Optional[str | os.PathLike[str]] = None,
        acl_policy_path: Optional[str | os.PathLike[str]] = None,
        plans_seed_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        def_acl, def_plans = default_config_paths()
        acl_data = _load_json(Path(acl_policy_path) if acl_policy_path else def_acl)
        plans_data = _load_json(Path(plans_seed_path) if plans_seed_path else def_plans)

        target_db = (
            Path(db_path)
            if db_path is not None
            else Path(os.environ.get("TUNNEL_VENT_DB_PATH", str(Path(tempfile.gettempdir()) / "tunnel_vent_rag.sqlite3")))
        )

        self.wal_store = VentWalStore(
            db_path=target_db,
            seed_editions=plans_data.get("plans", []),
            seed_acl_policy=acl_data,
        )
        snap = self.wal_store.load_snapshot()
        self.lexer = JetfanDialogLexerService()
        self.acl_pruner = SectionAclPrunerService(
            policy=AclPolicyConfig.from_dict(snap.acl_policy),
            initial_config_hash=snap.config_hash,
        )
        self.rev_resolver = SmokeRevResolverService(initial_config_hash=snap.config_hash)
        self.fuser = VentClauseFuserService()
        self.ground_checker = TunnelGroundCheckService()
        self.cite_ledger = JetfanCiteLedgerService(initial_config_hash=snap.config_hash)
        self.vault = VentEditionVaultService(
            wal_store=self.wal_store,
            acl_pruner=self.acl_pruner,
            rev_resolver=self.rev_resolver,
            cite_ledger=self.cite_ledger,
        )
        self.evaluator = TunnelRagEvalService()
        self._turn_seq = 0

    def ask_turn(
        self,
        *,
        query: str,
        operator: OperatorAclContext,
        as_of_utc: str = "2026-06-15T06:30:00Z",
        context: Optional[DialogContext] = None,
        turn_index: int = 0,
        top_k: int = 4,
        candidate_draft: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Tuple[Dict[str, object], DialogContext]:
        self._turn_seq += 1
        turn_id = f"TURN-{self._turn_seq:04d}"

        lexed: LexedDialogTurn
        lexed, next_ctx = self.lexer.lex_turn(query, context=context, turn_index=turn_index)

        snap = self.wal_store.load_snapshot()
        editions = snap.editions

        # Step 1: Pre-retrieval ACL pruning BEFORE any scoring
        acl_descriptors = [
            PlanAclDescriptor(
                plan_id=str(ed["plan_id"]),
                section_id=str(ed.get("section_id", "")),
                bore=str(ed.get("bore", "")),
                cross_passages=tuple(str(x) for x in ed.get("cross_passages", ())),
                required_clearance=int(ed.get("required_clearance", 1)),
                allowed_roles=tuple(str(x) for x in ed.get("allowed_roles", ())),
                tags=tuple(str(x) for x in ed.get("tags", ())),
            )
            for ed in editions
        ]
        acl_result = self.acl_pruner.prune(
            operator=operator,
            plans=acl_descriptors,
            config_hash=snap.config_hash,
        )
        authorized_set = set(acl_result.authorized_plan_ids)
        acl_denied_ids = tuple(r.plan_id for r in acl_result.denied_records)

        # Step 2: Revision-chain DAG cycle break & UTC half-open validity filtering
        rev_nodes = [
            RevisionEditionNode(
                plan_id=str(ed["plan_id"]),
                edition_version=int(ed.get("edition_version", 1)),
                status=str(ed.get("status", "active")),
                section_id=str(ed.get("section_id", "")),
                bore=str(ed.get("bore", "")),
                hazard_mode=str(ed.get("hazard_mode", "")),
                effective_start_utc=str(ed["effective_start_utc"]),
                effective_end_utc=str(ed["effective_end_utc"]),
                supersedes_plan_id=ed.get("supersedes_plan_id"),
                superseded_by=ed.get("superseded_by"),
            )
            for ed in editions
            if str(ed["plan_id"]) in authorized_set
        ]
        rev_result = self.rev_resolver.resolve(
            editions=rev_nodes,
            as_of_utc=as_of_utc,
            config_hash=snap.config_hash,
        )
        valid_plan_set = set(rev_result.valid_plan_ids)
        revoked_blocked_ids = tuple(
            b.plan_id for b in rev_result.blocked_records
            if b.status in {"revoked", "superseded"} or "SUPERSEDED" in b.reason_code or "REVOKED" in b.reason_code
        )

        # Step 3: Build eligible clause pool strictly from authorized & valid plans
        eligible_clauses: List[ClauseCandidate] = []
        for ed in editions:
            pid = str(ed["plan_id"])
            if pid not in authorized_set or pid not in valid_plan_set:
                continue
            for cl in ed.get("clauses", ()):
                eligible_clauses.append(
                    ClauseCandidate(
                        clause_id=str(cl["clause_id"]),
                        plan_id=pid,
                        edition_version=int(ed.get("edition_version", 1)),
                        section_id=str(ed.get("section_id", "")),
                        bore=str(ed.get("bore", "")),
                        hazard_mode=str(ed.get("hazard_mode", "")),
                        action_text=str(cl.get("action", "")),
                        fan_ids=tuple(str(f) for f in cl.get("fan_ids", ())),
                        cross_passages=tuple(str(x) for x in ed.get("cross_passages", ())),
                        tags=tuple(str(t) for t in ed.get("tags", ())),
                        wind_speed_mps=float(cl.get("wind_speed_mps", 0.0)),
                        direction=str(cl.get("direction", "forward")),
                        damper_state=str(cl.get("damper_state", "open")),
                        ips_weight=float(cl.get("ips_weight", 1.0)),
                        interlock_prerequisites=tuple(
                            str(p) for p in cl.get("interlock_prerequisites", ())
                        ),
                    )
                )

        # If operator explicitly targeted a bore or section, ensure at least one eligible clause matches it.
        if eligible_clauses and lexed.resolved_bore is not None:
            bore_matches = [c for c in eligible_clauses if c.bore == lexed.resolved_bore]
            if not bore_matches:
                eligible_clauses = []

        if not eligible_clauses:
            has_acl_deny_for_target = any(
                r.bore == lexed.resolved_bore or r.section_id == lexed.resolved_section
                for r in acl_result.denied_records
            )
            decision = "REFUSED_ACL" if (not authorized_set or has_acl_deny_for_target) else "REFUSED_NO_VALID_PLAN"
            reason = (
                "TARGET_BORE_ACL_DENIED"
                if has_acl_deny_for_target
                else ("ALL_PLANS_ACL_DENIED" if not authorized_set else "NO_ACTIVE_EDITION_IN_WINDOW")
            )
            ledger_entry = self.cite_ledger.append_record(
                turn_id=turn_id,
                operator_id=operator.operator_id,
                shift_role=operator.shift_role,
                decision=decision,
                abstained=True,
                abstain_reason=reason,
                acl_denied_plan_ids=acl_denied_ids,
                revoked_blocked_plan_ids=revoked_blocked_ids,
                config_hash=snap.config_hash,
            )
            payload = {
                "turn_id": turn_id,
                "config_hash": snap.config_hash,
                "vault_version": snap.version,
                "lexed": lexed.to_dict(),
                "acl_prune": acl_result.to_dict(),
                "revision_resolve": rev_result.to_dict(),
                "fusion": {"candidate_pool_size": 0, "hits": []},
                "grounding": {
                    "decision": decision,
                    "abstained": True,
                    "abstain_reason": reason,
                    "checklist_sentences": [],
                    "cited_clause_ids": [],
                    "cited_plan_ids": [],
                    "grounding_coverage": 0.0,
                },
                "ledger_entry": ledger_entry.to_dict(),
            }
            return payload, next_ctx

        # Step 4: Hybrid BM25 + dense RRF fusion
        fuse_query = FuseQuerySpec(
            query_text=lexed.cleaned_text,
            search_terms=lexed.search_terms,
            target_bore=lexed.resolved_bore,
            target_section=lexed.resolved_section,
            target_hazard=lexed.resolved_hazard,
            target_fan_ids=lexed.resolved_fan_ids,
            target_cross_passages=lexed.resolved_cross_passages,
            top_k=top_k,
        )
        fuse_result = self.fuser.fuse(fuse_query, eligible_clauses)

        # Step 5: Sentence-level grounding check + Helmholtz OOD gate
        evidence_items = [
            GroundingEvidenceItem(
                clause_id=hit.clause_id,
                plan_id=hit.plan_id,
                edition_version=hit.edition_version,
                section_id=hit.section_id,
                bore=hit.bore,
                action_text=hit.action_text,
                fan_ids=hit.fan_ids,
                wind_speed_mps=hit.wind_speed_mps,
                direction=hit.direction,
                damper_state=hit.damper_state,
                bm25_raw=hit.bm25_raw,
                dense_raw=hit.dense_raw,
                rrf_score=hit.rrf_score,
                matched_terms=hit.matched_terms,
                cross_passages=hit.cross_passages,
                interlock_prerequisites=hit.interlock_prerequisites,
            )
            for hit in fuse_result.hits
        ]
        # A concurrent withdrawal may land between the retrieval window check and the
        # signature; any ledger write is gated on a fresh issuance snapshot so a signed
        # checklist can never cite a clause that was already invalid when it was signed.
        issuance_snap = self.wal_store.load_snapshot()
        valid_at_issuance = self._revalidate_snapshot_at_issuance(issuance_snap, as_of_utc)
        grounding_report = self.ground_checker.verify(
            query_text=lexed.cleaned_text,
            evidence_items=evidence_items,
            candidate_draft=candidate_draft,
            valid_plan_ids=valid_at_issuance,
        )

        if request_id:
            prior = self.cite_ledger.find_by_request_id(request_id)
            if prior is not None:
                return (
                    self._payload_from_prior_turn(
                        prior,
                        lexed=lexed,
                        acl_result=acl_result,
                        rev_result=rev_result,
                        fuse_result=fuse_result,
                        snap_config_hash=snap.config_hash,
                        snap_version=snap.version,
                    ),
                    next_ctx,
                )

        # Step 6: Append the signed checklist. A retried issuance (same request_id)
        # dedupes to the previously committed entry so a lost receipt never double
        # records a signed checklist in the hash-chained ledger.
        ledger_entry = self.cite_ledger.append_record(
            turn_id=turn_id,
            operator_id=operator.operator_id,
            shift_role=operator.shift_role,
            decision=grounding_report.decision,
            abstained=grounding_report.abstained,
            abstain_reason=grounding_report.abstain_reason,
            cited_plan_ids=grounding_report.cited_plan_ids,
            cited_clause_ids=grounding_report.cited_clause_ids,
            acl_denied_plan_ids=acl_denied_ids,
            revoked_blocked_plan_ids=revoked_blocked_ids,
            config_hash=issuance_snap.config_hash,
            request_id=request_id,
            issued_action_ids=tuple(a.cited_clause_id for a in grounding_report.issued_actions),
            issued_action_effects=tuple(
                _canonical_action_effect(a) for a in grounding_report.issued_actions
            ),
        )

        payload = {
            "turn_id": turn_id,
            "config_hash": snap.config_hash,
            "vault_version": snap.version,
            "lexed": lexed.to_dict(),
            "acl_prune": acl_result.to_dict(),
            "revision_resolve": rev_result.to_dict(),
            "fusion": fuse_result.to_dict(),
            "grounding": grounding_report.to_dict(),
            "ledger_entry": ledger_entry.to_dict(),
        }
        return payload, next_ctx

    def _revalidate_at_issuance(self, as_of_utc: str) -> Tuple[str, ...]:
        """Re-run revision validity against the live vault immediately before signature."""
        return self._revalidate_snapshot_at_issuance(self.wal_store.load_snapshot(), as_of_utc)

    def _revalidate_snapshot_at_issuance(
        self, snap: WalStoreSnapshot, as_of_utc: str
    ) -> Tuple[str, ...]:
        """Re-run revision validity over one vault snapshot at signing time.

        This closes the race where a concurrent revoke/supersede lands between the
        retrieval-time window check and the actual signing of the checklist: a clause
        whose plan is no longer valid at issuance is dropped from signing.
        """
        nodes = [
            RevisionEditionNode(
                plan_id=str(ed["plan_id"]),
                edition_version=int(ed.get("edition_version", 1)),
                status=str(ed.get("status", "active")),
                section_id=str(ed.get("section_id", "")),
                bore=str(ed.get("bore", "")),
                hazard_mode=str(ed.get("hazard_mode", "")),
                effective_start_utc=str(ed["effective_start_utc"]),
                effective_end_utc=str(ed["effective_end_utc"]),
                supersedes_plan_id=ed.get("supersedes_plan_id"),
                superseded_by=ed.get("superseded_by"),
            )
            for ed in snap.editions
        ]
        return self.rev_resolver.resolve(
            editions=nodes,
            as_of_utc=as_of_utc,
            config_hash=snap.config_hash,
        ).valid_plan_ids

    def _payload_from_prior_turn(
        self,
        entry: CitationLedgerEntry,
        *,
        lexed: LexedDialogTurn,
        acl_result: object,
        rev_result: object,
        fuse_result: object,
        snap_config_hash: str,
        snap_version: int,
    ) -> Dict[str, object]:
        """Re-emit the original signed checklist for a retried request without re-recording."""
        return {
            "turn_id": entry.turn_id,
            "config_hash": entry.config_hash,
            "vault_version": snap_version,
            "lexed": lexed.to_dict(),
            "acl_prune": acl_result.to_dict() if hasattr(acl_result, "to_dict") else acl_result,
            "revision_resolve": rev_result.to_dict() if hasattr(rev_result, "to_dict") else rev_result,
            "fusion": fuse_result.to_dict() if hasattr(fuse_result, "to_dict") else fuse_result,
            "grounding": {
                "decision": entry.decision,
                "abstained": entry.abstained,
                "abstain_reason": entry.abstain_reason or None,
                "issued_action_ids": list(entry.issued_action_ids),
                "issued_action_effects": list(entry.issued_action_effects),
                "replayed_from_ledger": True,
            },
            "ledger_entry": entry.to_dict(),
        }

    def ask_conversation(
        self,
        *,
        turns: Sequence[str],
        operator: OperatorAclContext,
        as_of_utc: str = "2026-06-15T06:30:00Z",
        top_k: int = 4,
        request_id: Optional[str] = None,
    ) -> Dict[str, object]:
        ctx = DialogContext()
        turn_results: List[Dict[str, object]] = []
        for idx, utterance in enumerate(turns):
            res, ctx = self.ask_turn(
                query=utterance,
                operator=operator,
                as_of_utc=as_of_utc,
                context=ctx,
                turn_index=idx,
                top_k=top_k,
                request_id=(
                    f"{request_id}#{idx}" if request_id and len(turns) > 1 else request_id
                ),
            )
            turn_results.append(res)
        return {
            "operator_id": operator.operator_id,
            "shift_role": operator.shift_role,
            "turn_count": len(turn_results),
            "final_context": ctx.to_dict(),
            "turns": turn_results,
            "ledger_verification": self.cite_ledger.verify_chain().to_dict(),
        }

    def transition_edition(self, request: EditionTransitionRequest) -> EditionTransitionResult:
        return self.vault.transition(request)

    def run_eval(
        self,
        cases_payload: Optional[Sequence[Mapping[str, object]]] = None,
        k: int = 5,
    ) -> EvalSummaryReport:
        if cases_payload is None:
            _, _, eval_path = default_sample_paths()
            cases_payload = _load_json(eval_path)
        cases = [EvalQueryCase.from_dict(item) for item in cases_payload]
        return self.evaluator.evaluate(cases, k=k)

    def export_ledger(self, export_path: str | os.PathLike[str]) -> LedgerExportReceipt:
        return self.cite_ledger.export_json_atomic(export_path)

    def run_demo(self) -> Dict[str, object]:
        turns_path, _, _ = default_sample_paths()
        scenarios = _load_json(turns_path)
        primary = scenarios[0]
        op = OperatorAclContext(
            operator_id=str(primary["operator_id"]),
            shift_role=str(primary["shift_role"]),
            clearance_level=int(primary["clearance_level"]),
            allowed_bores=tuple(primary["allowed_bores"]),
            allowed_sections=tuple(primary["allowed_sections"]),
            allowed_cross_passages=tuple(primary["allowed_cross_passages"]),
        )
        conv = self.ask_conversation(
            turns=primary["turns"],
            operator=op,
            as_of_utc=str(primary["as_of_utc"]),
        )
        eval_report = self.run_eval()
        return {
            "mode": "demo",
            "scenario_id": primary["scenario_id"],
            "vault_inventory": self.vault.inventory().to_dict(),
            "conversation": conv,
            "offline_eval": eval_report.to_dict(),
        }

    def run_degraded_scenarios(self) -> Dict[str, object]:
        turns_path, chains_path, _ = default_sample_paths()
        scenarios = _load_json(turns_path)
        chains = _load_json(chains_path)

        # 1. ACL restricted request
        acl_scn = scenarios[1]
        op_restricted = OperatorAclContext(
            operator_id=str(acl_scn["operator_id"]),
            shift_role=str(acl_scn["shift_role"]),
            clearance_level=int(acl_scn["clearance_level"]),
            allowed_bores=tuple(acl_scn["allowed_bores"]),
            allowed_sections=tuple(acl_scn["allowed_sections"]),
            allowed_cross_passages=tuple(acl_scn["allowed_cross_passages"]),
        )
        acl_outcome, _ = self.ask_turn(
            query=str(acl_scn["turns"][0]),
            operator=op_restricted,
            as_of_utc=str(acl_scn["as_of_utc"]),
        )

        # 2. OOD query abstention
        ood_scn = scenarios[2]
        op_chief = OperatorAclContext(
            operator_id=str(ood_scn["operator_id"]),
            shift_role=str(ood_scn["shift_role"]),
            clearance_level=int(ood_scn["clearance_level"]),
            allowed_bores=tuple(ood_scn["allowed_bores"]),
            allowed_sections=tuple(ood_scn["allowed_sections"]),
            allowed_cross_passages=tuple(ood_scn["allowed_cross_passages"]),
        )
        ood_outcome, _ = self.ask_turn(
            query=str(ood_scn["turns"][0]),
            operator=op_chief,
            as_of_utc=str(ood_scn["as_of_utc"]),
        )

        # 3. Cyclic & overlapping revision chain resolution
        cycle_nodes = [
            RevisionEditionNode(
                plan_id=str(item["plan_id"]),
                edition_version=int(item["edition_version"]),
                status=str(item["status"]),
                section_id=str(item["section_id"]),
                bore=str(item["bore"]),
                hazard_mode=str(item["hazard_mode"]),
                effective_start_utc=str(item["effective_start_utc"]),
                effective_end_utc=str(item["effective_end_utc"]),
                supersedes_plan_id=item.get("supersedes_plan_id"),
            )
            for item in chains["editions"]
        ]
        rev_diag = self.rev_resolver.resolve(cycle_nodes, as_of_utc=str(chains["as_of_utc"]))

        # 4. All-negative evaluation bucket
        all_neg = self.evaluator.evaluate(
            [EvalQueryCase(query_id="NEG-OOD-1", relevant_clause_ids=(), predicted_clause_ids=())],
            k=5,
        )

        # 5. Blocker-file DB fallback probe
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "blocker_file"
            blocker.write_text("regular-file-blocker", encoding="utf-8")
            _, def_plans = default_config_paths()
            def_acl, _ = default_config_paths()
            fallback_store = VentWalStore(
                db_path=blocker / "nested.sqlite3",
                seed_editions=_load_json(def_plans).get("plans", []),
                seed_acl_policy=_load_json(def_acl),
            )
            fallback_info = {
                "degraded_fallback": fallback_store.degraded_fallback,
                "fallback_reason": fallback_store.fallback_reason,
                "effective_db_path": fallback_store.effective_db_path,
            }

        return {
            "mode": "degraded",
            "acl_restricted_outcome": acl_outcome,
            "ood_abstention_outcome": ood_outcome,
            "revision_cycle_and_overlap": rev_diag.to_dict(),
            "all_negative_eval": all_neg.to_dict(),
            "blocker_path_fallback": fallback_info,
        }
