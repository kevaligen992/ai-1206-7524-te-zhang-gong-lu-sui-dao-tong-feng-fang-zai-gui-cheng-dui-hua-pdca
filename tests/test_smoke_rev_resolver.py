"""Unit tests for smoke_rev_resolver DAG cycle breaking, UTC half-open windows, and overlaps."""

import unittest

from tunnel_vent_rag.smoke_rev_resolver import (
    RevisionEditionNode,
    SmokeRevResolverService,
    parse_utc_epoch_seconds,
)


class TestSmokeRevResolver(unittest.TestCase):
    def setUp(self) -> None:
        self.resolver = SmokeRevResolverService(initial_config_hash="rev-cfg-1")

    def test_cycle_and_self_loop_broken_deterministically(self) -> None:
        nodes = [
            RevisionEditionNode("SOP-A", 1, "active", "SEC-N2", "left_bore", "fire_smoke", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", supersedes_plan_id="SOP-B"),
            RevisionEditionNode("SOP-B", 2, "active", "SEC-N2", "left_bore", "fire_smoke", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", supersedes_plan_id="SOP-A"),
            RevisionEditionNode("SOP-SELF", 1, "active", "SEC-S1", "right_bore", "co_exceed", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", supersedes_plan_id="SOP-SELF"),
        ]
        res1 = self.resolver.resolve(nodes, as_of_utc="2026-06-15T00:00:00Z")
        res2 = self.resolver.resolve(list(reversed(nodes)), as_of_utc="2026-06-15T00:00:00Z")

        self.assertGreaterEqual(len(res1.broken_cycles), 2)
        self.assertEqual(res1.broken_cycles, res2.broken_cycles)
        self.assertEqual(res1.topological_order, res2.topological_order)
        reasons = {c.reason_code for c in res1.broken_cycles}
        self.assertIn("CYCLE_BROKEN", reasons)
        self.assertIn("SELF_LOOP_BROKEN", reasons)

    def test_half_open_utc_boundary_and_mixed_timezone_equivalence(self) -> None:
        node = RevisionEditionNode(
            "SOP-WIN",
            1,
            "active",
            "SEC-N1",
            "left_bore",
            "fire_smoke",
            effective_start_utc="2026-06-15T08:00:00+08:00",  # 00:00:00Z
            effective_end_utc="2026-06-15T18:00:00+08:00",    # 10:00:00Z
        )
        # Exactly at start -> included
        r_start = self.resolver.resolve([node], as_of_utc="2026-06-15T00:00:00Z")
        self.assertEqual(r_start.valid_plan_ids, ("SOP-WIN",))

        # Exactly at end -> excluded by [start, end)
        r_end = self.resolver.resolve([node], as_of_utc="2026-06-15T10:00:00Z")
        self.assertEqual(r_end.valid_plan_ids, ())
        self.assertEqual(r_end.blocked_records[0].reason_code, "EXPIRED_AT_OR_AFTER_END")

    def test_revoked_and_superseded_editions_are_strictly_blocked(self) -> None:
        nodes = [
            RevisionEditionNode("SOP-REV", 1, "revoked", "SEC-N2", "left_bore", "fire_smoke", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z"),
            RevisionEditionNode("SOP-SUP", 1, "superseded", "SEC-N1", "left_bore", "fire_smoke", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", superseded_by="SOP-ACT"),
            RevisionEditionNode("SOP-ACT", 2, "active", "SEC-N1", "left_bore", "fire_smoke", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", supersedes_plan_id="SOP-SUP"),
        ]
        res = self.resolver.resolve(nodes, as_of_utc="2026-06-15T06:00:00Z")
        self.assertEqual(res.valid_plan_ids, ("SOP-ACT",))
        blocked_codes = {b.plan_id: b.reason_code for b in res.blocked_records}
        self.assertEqual(blocked_codes["SOP-REV"], "PLAN_REVOKED")
        self.assertEqual(blocked_codes["SOP-SUP"], "PLAN_SUPERSEDED")

    def test_pairwise_window_overlap_detected_within_same_scope(self) -> None:
        nodes = [
            RevisionEditionNode("SOP-O1", 1, "active", "SEC-N1", "left_bore", "fire_smoke", "2026-03-01T00:00:00Z", "2026-09-01T00:00:00Z"),
            RevisionEditionNode("SOP-O2", 2, "active", "SEC-N1", "left_bore", "fire_smoke", "2026-06-01T00:00:00Z", "2026-12-01T00:00:00Z"),
        ]
        res = self.resolver.resolve(nodes, as_of_utc="2026-07-01T00:00:00Z")
        self.assertEqual(len(res.overlaps), 1)
        self.assertEqual(res.overlaps[0].reason_code, "WINDOW_OVERLAP")
        self.assertEqual(res.overlaps[0].first_plan_id, "SOP-O1")
        self.assertEqual(res.overlaps[0].second_plan_id, "SOP-O2")

    def test_naive_timestamp_and_inverted_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_utc_epoch_seconds("2026-06-15T06:00:00")
        bad_node = RevisionEditionNode("SOP-BAD", 1, "active", "SEC-N1", "left_bore", "fire_smoke", "2026-07-01T00:00:00Z", "2026-06-01T00:00:00Z")
        with self.assertRaises(ValueError):
            self.resolver.resolve([bad_node], as_of_utc="2026-06-15T00:00:00Z")

    def test_cache_invalidation_on_config_hash_change(self) -> None:
        node = RevisionEditionNode("SOP-C", 1, "active", "SEC-N1", "left_bore", "fire_smoke", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z")
        r1 = self.resolver.resolve([node], as_of_utc="2026-06-15T00:00:00Z", config_hash="rev-cfg-1")
        r2 = self.resolver.resolve([node], as_of_utc="2026-06-15T00:00:00Z", config_hash="rev-cfg-1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        self.resolver.invalidate_cache("rev-cfg-2")
        r3 = self.resolver.resolve([node], as_of_utc="2026-06-15T00:00:00Z", config_hash="rev-cfg-2")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(self.resolver.invalidation_count, 1)


if __name__ == "__main__":
    unittest.main()
