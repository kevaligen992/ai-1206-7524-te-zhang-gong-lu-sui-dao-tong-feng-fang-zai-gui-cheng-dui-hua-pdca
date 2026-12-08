"""Pre-retrieval tunnel bore, cross-passage, and shift-role ACL pruning service."""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .contracts import (
    AclDeniedRecord,
    AclPolicyConfig,
    AclPruneResult,
    OperatorAclContext,
    PlanAclDescriptor,
    RoleAclRule,
)


def _matches_scope(target: str, granted: Sequence[str]) -> bool:
    if "*" in granted:
        return True
    return target in granted


def _intersects_scope(targets: Sequence[str], granted: Sequence[str]) -> bool:
    if not targets or "*" in granted:
        return True
    return any(t in granted for t in targets)


class SectionAclPrunerService:
    """Enforces pre-retrieval ACL pruning with config_hash-bound cache invalidation."""

    def __init__(self, policy: AclPolicyConfig, initial_config_hash: str = "seed-init") -> None:
        self._policy = policy
        self._active_config_hash = initial_config_hash
        self._cache: Dict[Tuple[object, ...], AclPruneResult] = {}
        self._invalidations: int = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidations

    def update_policy(self, policy: AclPolicyConfig, new_config_hash: str) -> None:
        self._policy = policy
        self.invalidate_cache(new_config_hash)

    def invalidate_cache(self, new_config_hash: str) -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidations += 1
        return cleared

    def prune(
        self,
        operator: OperatorAclContext,
        plans: Iterable[PlanAclDescriptor],
        config_hash: Optional[str] = None,
    ) -> AclPruneResult:
        if operator.clearance_level < 0:
            raise ValueError("Operator clearance_level must be non-negative.")

        effective_hash = config_hash or self._active_config_hash
        if effective_hash != self._active_config_hash:
            self.invalidate_cache(effective_hash)

        plan_list = sorted(plans, key=lambda p: p.plan_id)
        plan_digest = tuple((p.plan_id, p.section_id, p.bore, p.required_clearance, p.allowed_roles, p.tags) for p in plan_list)
        cache_key = (effective_hash, operator.cache_signature(), plan_digest)

        cached = self._cache.get(cache_key)
        if cached is not None:
            return AclPruneResult(
                config_hash=cached.config_hash,
                authorized_plan_ids=cached.authorized_plan_ids,
                denied_records=cached.denied_records,
                cache_hit=True,
                total_inspected=cached.total_inspected,
                metadata={"invalidations": self._invalidations},
            )

        authorized: List[str] = []
        denied: List[AclDeniedRecord] = []

        for plan in plan_list:
            deny_record = self._evaluate_plan(operator, plan)
            if deny_record is not None:
                denied.append(deny_record)
            else:
                authorized.append(plan.plan_id)

        result = AclPruneResult(
            config_hash=effective_hash,
            authorized_plan_ids=tuple(authorized),
            denied_records=tuple(denied),
            cache_hit=False,
            total_inspected=len(plan_list),
            metadata={"invalidations": self._invalidations},
        )
        self._cache[cache_key] = result
        return result

    def _evaluate_plan(
        self,
        operator: OperatorAclContext,
        plan: PlanAclDescriptor,
    ) -> Optional[AclDeniedRecord]:
        role_rule: Optional[RoleAclRule] = self._policy.role_rules.get(operator.shift_role)
        if role_rule is None:
            return AclDeniedRecord(
                plan_id=plan.plan_id,
                section_id=plan.section_id,
                bore=plan.bore,
                reason_code="UNKNOWN_SHIFT_ROLE",
                rule_id="POLICY-ROLE-MISSING",
            )

        effective_clearance = min(operator.clearance_level, role_rule.max_clearance)

        # Explicit deny rules always take precedence regardless of role grants.
        sorted_denies = sorted(self._policy.explicit_denies, key=lambda r: r.rule_id)
        for rule in sorted_denies:
            role_hit = not rule.roles or operator.shift_role in rule.roles
            bore_hit = not rule.bores or plan.bore in rule.bores
            tag_hit = not rule.tags or any(t in plan.tags for t in rule.tags)
            clr_hit = rule.max_clearance_below <= 0 or effective_clearance < rule.max_clearance_below
            if role_hit and bore_hit and tag_hit and clr_hit:
                return AclDeniedRecord(
                    plan_id=plan.plan_id,
                    section_id=plan.section_id,
                    bore=plan.bore,
                    reason_code=rule.reason,
                    rule_id=rule.rule_id,
                )

        if plan.allowed_roles and operator.shift_role not in plan.allowed_roles:
            return AclDeniedRecord(
                plan_id=plan.plan_id,
                section_id=plan.section_id,
                bore=plan.bore,
                reason_code="ROLE_NOT_ALLOWED",
                rule_id=f"PLAN-ROLE-{plan.plan_id}",
            )

        if effective_clearance < plan.required_clearance:
            return AclDeniedRecord(
                plan_id=plan.plan_id,
                section_id=plan.section_id,
                bore=plan.bore,
                reason_code="CLEARANCE_INSUFFICIENT",
                rule_id=f"PLAN-CLR-{plan.plan_id}",
            )

        if not (_matches_scope(plan.bore, role_rule.allowed_bores) and _matches_scope(plan.bore, operator.allowed_bores)):
            return AclDeniedRecord(
                plan_id=plan.plan_id,
                section_id=plan.section_id,
                bore=plan.bore,
                reason_code="BORE_NOT_AUTHORIZED",
                rule_id=f"ROLE-BORE-{role_rule.role_name}",
            )

        if not (
            _matches_scope(plan.section_id, role_rule.allowed_sections)
            and _matches_scope(plan.section_id, operator.allowed_sections)
        ):
            return AclDeniedRecord(
                plan_id=plan.plan_id,
                section_id=plan.section_id,
                bore=plan.bore,
                reason_code="SECTION_NOT_AUTHORIZED",
                rule_id=f"ROLE-SEC-{role_rule.role_name}",
            )

        if plan.bore == "cross_passage":
            op_xc = operator.allowed_cross_passages or role_rule.allowed_cross_passages
            if not (
                _intersects_scope(plan.cross_passages, role_rule.allowed_cross_passages)
                and _intersects_scope(plan.cross_passages, op_xc)
            ):
                return AclDeniedRecord(
                    plan_id=plan.plan_id,
                    section_id=plan.section_id,
                    bore=plan.bore,
                    reason_code="CROSS_PASSAGE_NOT_AUTHORIZED",
                    rule_id=f"ROLE-XC-{role_rule.role_name}",
                )

        return None
