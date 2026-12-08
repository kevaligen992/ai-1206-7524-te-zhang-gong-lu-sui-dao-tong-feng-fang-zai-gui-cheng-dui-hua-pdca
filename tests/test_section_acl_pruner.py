"""Unit tests for section_acl_pruner pre-retrieval filtering and config_hash cache."""

import json
import unittest
from pathlib import Path

from tunnel_vent_rag.section_acl_pruner import (
    AclPolicyConfig,
    OperatorAclContext,
    PlanAclDescriptor,
    SectionAclPrunerService,
)


def _load_seed_policy() -> AclPolicyConfig:
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "configs" / "tunnel_acl_policy.json").read_text(encoding="utf-8"))
    return AclPolicyConfig.from_dict(data)


class TestSectionAclPruner(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = _load_seed_policy()
        self.pruner = SectionAclPrunerService(self.policy, initial_config_hash="cfg-v1")
        self.sample_plans = [
            PlanAclDescriptor("SOP-N1-FIRE-V2", "SEC-N1", "left_bore", ("XC-01",), 1, ("duty_monitor", "tunnel_chief")),
            PlanAclDescriptor("SOP-SHAFT-V1-HV", "SHAFT-V1", "exhaust_shaft", ("XC-04",), 4, ("vent_engineer", "tunnel_chief"), ("hv_substation_cutover",)),
            PlanAclDescriptor("SOP-XC-PRESS-V2", "SEC-N3", "cross_passage", ("XC-04", "XC-05"), 3, ("shift_leader", "tunnel_chief")),
        ]

    def test_duty_monitor_pruned_from_shaft_and_high_clearance_sops(self) -> None:
        op = OperatorAclContext("op_duty_1", "duty_monitor", 2, ("left_bore", "right_bore"), ("SEC-N1", "SEC-N2"))
        res = self.pruner.prune(op, self.sample_plans)

        self.assertEqual(res.authorized_plan_ids, ("SOP-N1-FIRE-V2",))
        denied_map = {r.plan_id: r.reason_code for r in res.denied_records}
        self.assertIn("SOP-SHAFT-V1-HV", denied_map)
        self.assertIn("SOP-XC-PRESS-V2", denied_map)

    def test_explicit_deny_overrides_permissive_operator_clearance(self) -> None:
        op = OperatorAclContext("op_duty_x", "duty_monitor", 5, ("exhaust_shaft", "left_bore"), ("SHAFT-V1", "SEC-N1"))
        shaft_no_tag = PlanAclDescriptor("SOP-SHAFT-PLAIN", "SHAFT-V1", "exhaust_shaft", (), 1, ("duty_monitor", "tunnel_chief"))
        res = self.pruner.prune(op, [*self.sample_plans, shaft_no_tag])
        denied_map = {r.plan_id: r.reason_code for r in res.denied_records}
        self.assertEqual(denied_map["SOP-SHAFT-PLAIN"], "ROLE_BORE_RESTRICTED")
        self.assertIn("SOP-SHAFT-V1-HV", denied_map)

    def test_cross_passage_scope_enforced_for_shift_leader(self) -> None:
        op_ok = OperatorAclContext("op_sl_1", "shift_leader", 3, ("cross_passage",), ("SEC-N3",), ("XC-05",))
        op_no = OperatorAclContext("op_sl_2", "shift_leader", 3, ("cross_passage",), ("SEC-N3",), ("XC-01",))

        res_ok = self.pruner.prune(op_ok, self.sample_plans)
        res_no = self.pruner.prune(op_no, self.sample_plans)
        self.assertIn("SOP-XC-PRESS-V2", res_ok.authorized_plan_ids)
        self.assertNotIn("SOP-XC-PRESS-V2", res_no.authorized_plan_ids)

    def test_unknown_shift_role_denies_all_plans(self) -> None:
        op = OperatorAclContext("op_guest", "contractor", 5, ("*",), ("*",))
        res = self.pruner.prune(op, self.sample_plans)
        self.assertEqual(res.authorized_plan_ids, ())
        self.assertTrue(all(r.reason_code == "UNKNOWN_SHIFT_ROLE" for r in res.denied_records))

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        op = OperatorAclContext("op_chief", "tunnel_chief", 5, ("*",), ("*",))
        r1 = self.pruner.prune(op, self.sample_plans, config_hash="cfg-v1")
        r2 = self.pruner.prune(op, self.sample_plans, config_hash="cfg-v1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        self.pruner.invalidate_cache("cfg-v2")
        r3 = self.pruner.prune(op, self.sample_plans, config_hash="cfg-v2")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.config_hash, "cfg-v2")
        self.assertEqual(self.pruner.invalidation_count, 1)

    def test_negative_clearance_rejected(self) -> None:
        op = OperatorAclContext("op_bad", "duty_monitor", -1, ("left_bore",), ("SEC-N1",))
        with self.assertRaises(ValueError):
            self.pruner.prune(op, self.sample_plans)


if __name__ == "__main__":
    unittest.main()
