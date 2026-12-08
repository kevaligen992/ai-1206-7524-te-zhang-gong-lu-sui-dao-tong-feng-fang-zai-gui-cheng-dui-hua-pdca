"""End-to-end integration tests covering pipeline, CLI, and ThreadingHTTPServer API."""

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from tunnel_vent_rag.cli import main as cli_main
from tunnel_vent_rag.pipeline import TunnelVentPipeline
from tunnel_vent_rag.section_acl_pruner import OperatorAclContext
from tunnel_vent_rag.server import create_server


class TestEndToEnd(unittest.TestCase):
    def test_multi_turn_pipeline_prunes_unauthorized_and_never_cites_revoked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "e2e.sqlite3")
            op = OperatorAclContext(
                operator_id="op_duty_07",
                shift_role="duty_monitor",
                clearance_level=2,
                allowed_bores=("left_bore", "right_bore"),
                allowed_sections=("SEC-N1", "SEC-N2", "SEC-S1", "SEC-S2"),
                allowed_cross_passages=("XC-01", "XC-02", "XC-03"),
            )
            conv = pipe.ask_conversation(
                turns=[
                    "\ufeff左线Ｋ１２＋５００　ＪＦ－Ｎ０４附近货车起火冒烟🔥，\u200b风机怎么控烟？",
                    "如果烟雾扩到\u200cＸＣ－０３横通道呢，上游风机能直接反吹吗？",
                ],
                operator=op,
                as_of_utc="2026-06-15T14:30:00+08:00",
            )
            self.assertEqual(conv["turn_count"], 2)
            for turn in conv["turns"]:
                self.assertEqual(turn["grounding"]["decision"], "CHECKLIST_ISSUED")
                self.assertNotIn("SOP-N2-FIRE-REVOKED", turn["grounding"]["cited_plan_ids"])
                self.assertNotIn("SOP-SHAFT-V1-HV", turn["grounding"]["cited_plan_ids"])
                self.assertEqual(turn["ledger_entry"]["cited_revoked_count"], 0)
            self.assertTrue(conv["ledger_verification"]["valid"])

    def test_cli_demo_degraded_ask_edition_and_eval_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "cli.sqlite3")
            for argv in (
                ["--db-path", db_file, "demo"],
                ["--db-path", db_file, "degraded"],
                ["--db-path", db_file, "ask", "--query", "左线K12+500 JF-N04起火控烟"],
                ["--db-path", db_file, "edition", "--action", "inventory"],
                ["--db-path", db_file, "eval"],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(argv)
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertIsInstance(parsed, dict)

    def test_http_server_healthz_routes_ask_and_error_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            srv = create_server(
                host="127.0.0.1",
                port=0,
                db_path=str(Path(tmpdir) / "http.sqlite3"),
                export_dir=str(Path(tmpdir) / "exports"),
            )
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    hz = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(hz["status"], "ok")

                with urllib.request.urlopen(f"{base}/routes", timeout=3) as resp:
                    routes = json.loads(resp.read().decode("utf-8"))["routes"]
                    self.assertTrue(any(r["path"] == "/api/v1/vent/ask" for r in routes))

                ask_req = urllib.request.Request(
                    f"{base}/api/v1/vent/ask",
                    data=json.dumps(
                        {
                            "operator": {
                                "operator_id": "op_http_1",
                                "shift_role": "duty_monitor",
                                "clearance_level": 2,
                                "allowed_bores": ["left_bore"],
                                "allowed_sections": ["SEC-N1", "SEC-N2"],
                                "allowed_cross_passages": ["XC-01", "XC-02", "XC-03"],
                            },
                            "query": "左线K12+500 JF-N04起火怎么控烟？",
                            "as_of_utc": "2026-06-15T06:30:00Z",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ask_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    ask_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ask_data["grounding"]["decision"], "CHECKLIST_ISSUED")

                # Invalid JSON returns HTTP 400
                bad_req = urllib.request.Request(
                    f"{base}/api/v1/vent/ask",
                    data=b"{bad-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(http_err.exception.code, 400)
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_http_edition_transition_stale_version_returns_409_and_export_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            srv = create_server(
                host="127.0.0.1",
                port=0,
                db_path=str(Path(tmpdir) / "http_ed.sqlite3"),
                export_dir=str(Path(tmpdir) / "exports"),
            )
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                stale_req = urllib.request.Request(
                    f"{base}/api/v1/editions/transition",
                    data=json.dumps({"action": "revoke", "plan_id": "SOP-S1-CO-V1", "expected_version": 99}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as err:
                    urllib.request.urlopen(stale_req, timeout=3)
                self.assertEqual(err.exception.code, 409)

                exp_req = urllib.request.Request(
                    f"{base}/api/v1/ledger/export",
                    data=json.dumps({"filename": "audit_export.json"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(exp_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    exp_data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(Path(exp_data["export_path"]).is_file())
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_degraded_scenarios_run_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "deg.sqlite3")
            deg = pipe.run_degraded_scenarios()
            self.assertEqual(deg["acl_restricted_outcome"]["grounding"]["decision"], "REFUSED_ACL")
            self.assertEqual(deg["ood_abstention_outcome"]["grounding"]["decision"], "REFUSED_OOD")
            self.assertTrue(deg["blocker_path_fallback"]["degraded_fallback"])
            self.assertEqual(deg["all_negative_eval"]["status_code"], "ALL_NEGATIVE_BUCKET")

    def test_revoking_active_plan_immediately_blocks_it_in_subsequent_ask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = TunnelVentPipeline(db_path=Path(tmpdir) / "revoke_live.sqlite3")
            op = OperatorAclContext("op_1", "duty_monitor", 2, ("right_bore",), ("SEC-S1",))
            r1, _ = pipe.ask_turn(query="右线SEC-S1一氧化碳超标120ppm怎么处理？", operator=op)
            self.assertEqual(r1["grounding"]["decision"], "CHECKLIST_ISSUED")
            self.assertIn("SOP-S1-CO-V1", r1["grounding"]["cited_plan_ids"])

            snap = pipe.vault.current_snapshot()
            pipe.vault.revoke_plan(plan_id="SOP-S1-CO-V1", expected_version=snap.version)
            r2, _ = pipe.ask_turn(query="右线SEC-S1一氧化碳超标120ppm怎么处理？", operator=op)
            self.assertTrue(r2["grounding"]["abstained"])
            self.assertNotIn("SOP-S1-CO-V1", r2["grounding"]["cited_plan_ids"])


if __name__ == "__main__":
    unittest.main()
