"""Data contracts for pre-retrieval tunnel bore, cross-passage, and shift-role ACL pruning."""

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class RoleAclRule:
    """Policy ceiling assigned to a tunnel control-room shift role."""

    role_name: str
    max_clearance: int
    allowed_bores: Tuple[str, ...]
    allowed_sections: Tuple[str, ...]
    allowed_cross_passages: Tuple[str, ...]


@dataclass(frozen=True)
class ExplicitDenyRule:
    """Explicit deny rule that always overrides allow grants."""

    rule_id: str
    roles: Tuple[str, ...] = ()
    bores: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    max_clearance_below: int = 0
    reason: str = "EXPLICIT_DENY"


@dataclass(frozen=True)
class AclPolicyConfig:
    """Loaded tunnel ACL policy with deterministic config digest."""

    policy_version: int
    default_effect: str
    role_rules: Mapping[str, RoleAclRule]
    explicit_denies: Tuple[ExplicitDenyRule, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "AclPolicyConfig":
        raw_roles = payload.get("roles") or {}
        if not isinstance(raw_roles, Mapping):
            raise ValueError("ACL policy 'roles' must be a mapping.")
        parsed_roles: Dict[str, RoleAclRule] = {}
        for role_name, spec in raw_roles.items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"Role rule for {role_name} must be a mapping.")
            parsed_roles[str(role_name)] = RoleAclRule(
                role_name=str(role_name),
                max_clearance=int(spec.get("max_clearance", 1)),
                allowed_bores=tuple(str(x) for x in spec.get("allowed_bores", ())),
                allowed_sections=tuple(str(x) for x in spec.get("allowed_sections", ())),
                allowed_cross_passages=tuple(str(x) for x in spec.get("allowed_cross_passages", ())),
            )

        raw_denies = payload.get("explicit_denies") or ()
        denies = []
        for item in raw_denies:
            if not isinstance(item, Mapping):
                continue
            denies.append(
                ExplicitDenyRule(
                    rule_id=str(item.get("rule_id", "DENY")),
                    roles=tuple(str(x) for x in item.get("roles", ())),
                    bores=tuple(str(x) for x in item.get("bores", ())),
                    tags=tuple(str(x) for x in item.get("tags", ())),
                    max_clearance_below=int(item.get("max_clearance_below", 0)),
                    reason=str(item.get("reason", "EXPLICIT_DENY")),
                )
            )
        return cls(
            policy_version=int(payload.get("policy_version", 1)),
            default_effect=str(payload.get("default_effect", "deny")),
            role_rules=parsed_roles,
            explicit_denies=tuple(denies),
        )


@dataclass(frozen=True)
class OperatorAclContext:
    """Caller identity and tunnel jurisdiction supplied before retrieval scoring."""

    operator_id: str
    shift_role: str
    clearance_level: int
    allowed_bores: Tuple[str, ...]
    allowed_sections: Tuple[str, ...]
    allowed_cross_passages: Tuple[str, ...] = ()

    def cache_signature(self) -> Tuple[object, ...]:
        return (
            self.operator_id,
            self.shift_role,
            self.clearance_level,
            tuple(sorted(self.allowed_bores)),
            tuple(sorted(self.allowed_sections)),
            tuple(sorted(self.allowed_cross_passages)),
        )


@dataclass(frozen=True)
class PlanAclDescriptor:
    """Minimal pre-retrieval ACL metadata for a ventilation SOP edition."""

    plan_id: str
    section_id: str
    bore: str
    cross_passages: Tuple[str, ...]
    required_clearance: int
    allowed_roles: Tuple[str, ...]
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AclDeniedRecord:
    """Audit record explaining why an SOP was pruned before scoring."""

    plan_id: str
    section_id: str
    bore: str
    reason_code: str
    rule_id: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "plan_id": self.plan_id,
            "section_id": self.section_id,
            "bore": self.bore,
            "reason_code": self.reason_code,
            "rule_id": self.rule_id,
        }


@dataclass(frozen=True)
class AclPruneResult:
    """Output of pre-retrieval ACL pruning, including cache hit telemetry."""

    config_hash: str
    authorized_plan_ids: Tuple[str, ...]
    denied_records: Tuple[AclDeniedRecord, ...]
    cache_hit: bool = False
    total_inspected: int = 0
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "config_hash": self.config_hash,
            "authorized_plan_ids": list(self.authorized_plan_ids),
            "denied_records": [r.to_dict() for r in self.denied_records],
            "cache_hit": self.cache_hit,
            "total_inspected": self.total_inspected,
        }
