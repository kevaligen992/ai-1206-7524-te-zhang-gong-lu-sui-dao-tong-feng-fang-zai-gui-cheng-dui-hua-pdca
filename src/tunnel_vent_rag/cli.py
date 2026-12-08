"""Command-line interface for tunnel_vent_rag returning structured JSON."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .pipeline import TunnelVentPipeline
from .section_acl_pruner import OperatorAclContext
from .vent_edition_vault import EditionTransitionRequest
from .vent_wal_store import StaleVersionError


def _parse_csv(raw: str) -> tuple[str, ...]:
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return tuple(items)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tunnel_vent_rag.cli",
        description="Tunnel ventilation disaster-control RAG CLI (pure stdlib JSON output).",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite WAL database path.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run full multi-turn tunnel ventilation demo and offline eval.")
    sub.add_parser("degraded", help="Run dirty, ACL-denied, OOD, cycle, and blocker-path degraded demos.")

    ask_p = sub.add_parser("ask", help="Run single-turn or multi-turn tunnel ventilation retrieval.")
    ask_p.add_argument("--query", required=True, help="Primary operator utterance.")
    ask_p.add_argument("--followup", action="append", default=[], help="Optional follow-up utterances.")
    ask_p.add_argument("--operator-id", default="op_duty_01")
    ask_p.add_argument("--role", default="duty_monitor")
    ask_p.add_argument("--clearance", type=int, default=2)
    ask_p.add_argument("--bores", default="left_bore,right_bore")
    ask_p.add_argument("--sections", default="SEC-N1,SEC-N2,SEC-S1,SEC-S2")
    ask_p.add_argument("--cross-passages", default="XC-01,XC-02,XC-03")
    ask_p.add_argument("--as-of", default="2026-06-15T06:30:00Z")
    ask_p.add_argument("--top-k", type=int, default=4)
    ask_p.add_argument("--request-id", default=None, help="Idempotency key for replayed issuance.")

    ed_p = sub.add_parser("edition", help="Inspect or mutate SOP editions with WAL optimistic lock.")
    ed_p.add_argument("--action", choices=["inventory", "publish", "supersede", "revoke"], default="inventory")
    ed_p.add_argument("--plan-id", default="")
    ed_p.add_argument("--expected-version", type=int, default=1)
    ed_p.add_argument("--supersedes-plan-id", default=None)
    ed_p.add_argument("--payload-json", default=None, help="JSON string or path to plan payload JSON.")

    ev_p = sub.add_parser("eval", help="Run offline RAG evaluation suite.")
    ev_p.add_argument("--dataset", default=None, help="Optional path to evaluation cases JSON.")
    ev_p.add_argument("--k", type=int, default=5)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = TunnelVentPipeline(db_path=args.db_path)

    output: Dict[str, Any]
    exit_code = 0

    if args.command == "demo":
        output = pipeline.run_demo()
    elif args.command == "degraded":
        output = pipeline.run_degraded_scenarios()
    elif args.command == "ask":
        op = OperatorAclContext(
            operator_id=args.operator_id,
            shift_role=args.role,
            clearance_level=args.clearance,
            allowed_bores=_parse_csv(args.bores),
            allowed_sections=_parse_csv(args.sections),
            allowed_cross_passages=_parse_csv(args.cross_passages),
        )
        turns: List[str] = [args.query, *list(args.followup)]
        output = pipeline.ask_conversation(
            turns=turns,
            operator=op,
            as_of_utc=args.as_of,
            top_k=args.top_k,
            request_id=args.request_id,
        )
    elif args.command == "edition":
        if args.action == "inventory":
            output = {
                "ok": True,
                "inventory": pipeline.vault.inventory().to_dict(),
                "events": pipeline.vault.list_audit_events(),
            }
        else:
            if not args.plan_id:
                output = {"ok": False, "error_code": "MISSING_PLAN_ID", "message": "--plan-id is required."}
                exit_code = 2
            else:
                plan_payload = None
                if args.payload_json:
                    p = Path(args.payload_json)
                    plan_payload = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(args.payload_json)
                try:
                    res = pipeline.transition_edition(
                        EditionTransitionRequest(
                            action=args.action,
                            plan_id=args.plan_id,
                            expected_version=args.expected_version,
                            plan_payload=plan_payload,
                            supersedes_plan_id=args.supersedes_plan_id,
                        )
                    )
                    output = {"ok": True, "transition": res.to_dict()}
                except StaleVersionError as exc:
                    output = {
                        "ok": False,
                        "error_code": "STALE_VERSION",
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                        "message": str(exc),
                    }
                    exit_code = 1
    elif args.command == "eval":
        cases_data = None
        if args.dataset:
            cases_data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        report = pipeline.run_eval(cases_payload=cases_data, k=args.k)
        output = {"ok": True, "eval_report": report.to_dict()}
    else:
        output = {"ok": False, "error_code": "UNKNOWN_COMMAND"}
        exit_code = 2

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
