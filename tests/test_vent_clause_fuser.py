"""Unit tests for vent_clause_fuser BM25 + dense RRF rank fusion."""

import unittest

from tunnel_vent_rag.vent_clause_fuser import (
    ClauseCandidate,
    FuseQuerySpec,
    VentClauseFuserService,
)


class TestVentClauseFuser(unittest.TestCase):
    def setUp(self) -> None:
        self.fuser = VentClauseFuserService()
        self.candidates = [
            ClauseCandidate(
                clause_id="CL-N2-1",
                plan_id="SOP-N2-FIRE-V3",
                edition_version=3,
                section_id="SEC-N2",
                bore="left_bore",
                hazard_mode="fire_smoke",
                action_text="左线SEC-N2火情扩散至XC-03横通道附近时，上游JF-N04维持3.2m/s正向定向推烟。",
                fan_ids=("JF-N04", "JF-N05"),
                cross_passages=("XC-02", "XC-03"),
                wind_speed_mps=3.2,
                direction="forward",
                damper_state="open",
                ips_weight=1.0,
            ),
            ClauseCandidate(
                clause_id="CL-N1-1",
                plan_id="SOP-N1-FIRE-V2",
                edition_version=2,
                section_id="SEC-N1",
                bore="left_bore",
                hazard_mode="fire_smoke",
                action_text="左线SEC-N1火灾启动JF-N01、JF-N02正向2.8m/s控烟。",
                fan_ids=("JF-N01", "JF-N02"),
                cross_passages=("XC-01",),
                wind_speed_mps=2.8,
                direction="forward",
                damper_state="open",
                ips_weight=1.2,
            ),
            ClauseCandidate(
                clause_id="CL-S1-1",
                plan_id="SOP-S1-CO-V1",
                edition_version=1,
                section_id="SEC-S1",
                bore="right_bore",
                hazard_mode="co_exceed",
                action_text="右线SEC-S1一氧化碳超100ppm启动JF-S01、JF-S02稀释通风。",
                fan_ids=("JF-S01", "JF-S02"),
                cross_passages=("XC-01",),
                wind_speed_mps=4.5,
                direction="forward",
                damper_state="open",
                ips_weight=1.5,
            ),
        ]

    def test_relevant_section_and_fan_clause_ranks_first(self) -> None:
        q = FuseQuerySpec(
            query_text="左线XC-03横通道附近JF-N04火情怎么控烟",
            search_terms=("左线", "XC-03", "JF-N04", "横通道", "控烟"),
            target_bore="left_bore",
            target_section="SEC-N2",
            target_hazard="fire_smoke",
            target_fan_ids=("JF-N04",),
            top_k=3,
        )
        res = self.fuser.fuse(q, self.candidates)
        self.assertEqual(res.hits[0].clause_id, "CL-N2-1")
        self.assertEqual(res.hits[0].sparse_rank, 1)

    def test_rrf_rank_and_score_invariant_to_raw_score_scaling(self) -> None:
        base_q = FuseQuerySpec(
            query_text="左线JF-N04火情控烟",
            search_terms=("左线", "JF-N04", "火情"),
            target_bore="left_bore",
            target_section="SEC-N2",
            sparse_scale=1.0,
            dense_scale=1.0,
        )
        scaled_sparse_q = FuseQuerySpec(
            query_text="左线JF-N04火情控烟",
            search_terms=("左线", "JF-N04", "火情"),
            target_bore="left_bore",
            target_section="SEC-N2",
            sparse_scale=10000.0,
            dense_scale=1.0,
        )
        scaled_dense_q = FuseQuerySpec(
            query_text="左线JF-N04火情控烟",
            search_terms=("左线", "JF-N04", "火情"),
            target_bore="left_bore",
            target_section="SEC-N2",
            sparse_scale=1.0,
            dense_scale=500.0,
        )

        r_base = self.fuser.fuse(base_q, self.candidates)
        r_sparse = self.fuser.fuse(scaled_sparse_q, self.candidates)
        r_dense = self.fuser.fuse(scaled_dense_q, self.candidates)

        self.assertEqual([h.clause_id for h in r_base.hits], [h.clause_id for h in r_sparse.hits])
        self.assertEqual([h.clause_id for h in r_base.hits], [h.clause_id for h in r_dense.hits])
        for hb, hs, hd in zip(r_base.hits, r_sparse.hits, r_dense.hits):
            self.assertAlmostEqual(hb.rrf_score, hs.rrf_score, places=12)
            self.assertAlmostEqual(hb.rrf_score, hd.rrf_score, places=12)

    def test_permutation_invariance_over_candidate_input_order(self) -> None:
        q = FuseQuerySpec(query_text="一氧化碳稀释通风", search_terms=("一氧化碳", "稀释通风"), top_k=3)
        r1 = self.fuser.fuse(q, self.candidates)
        r2 = self.fuser.fuse(q, list(reversed(self.candidates)))
        self.assertEqual([h.clause_id for h in r1.hits], [h.clause_id for h in r2.hits])

    def test_ips_debiased_score_reflects_propensity_weight(self) -> None:
        q = FuseQuerySpec(query_text="控烟", search_terms=("控烟",), top_k=3)
        res = self.fuser.fuse(q, self.candidates)
        for hit in res.hits:
            self.assertGreater(hit.rrf_score, 0.0)
            self.assertGreater(hit.ips_debiased_score, 0.0)

    def test_empty_candidate_pool_returns_empty_hits(self) -> None:
        q = FuseQuerySpec(query_text="左线控烟", search_terms=("左线",))
        res = self.fuser.fuse(q, [])
        self.assertEqual(res.candidate_pool_size, 0)
        self.assertEqual(res.hits, ())

    def test_invalid_scaling_or_rrf_k_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.fuser.fuse(FuseQuerySpec("test", (), rrf_k=0), self.candidates)
        with self.assertRaises(ValueError):
            self.fuser.fuse(FuseQuerySpec("test", (), sparse_scale=-2.0), self.candidates)


if __name__ == "__main__":
    unittest.main()
