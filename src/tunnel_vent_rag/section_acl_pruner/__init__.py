"""Public facade for pre-retrieval tunnel bore/section/shift-role ACL pruning."""

from .contracts import (
    AclDeniedRecord,
    AclPolicyConfig,
    AclPruneResult,
    OperatorAclContext,
    PlanAclDescriptor,
    RoleAclRule,
)
from .service import SectionAclPrunerService

__all__ = [
    "AclDeniedRecord",
    "AclPolicyConfig",
    "AclPruneResult",
    "OperatorAclContext",
    "PlanAclDescriptor",
    "RoleAclRule",
    "SectionAclPrunerService",
]
