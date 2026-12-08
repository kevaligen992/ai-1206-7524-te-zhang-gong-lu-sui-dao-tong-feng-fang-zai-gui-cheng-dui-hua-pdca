"""Standard-library ThreadingHTTPServer API for tunnel_vent_rag."""

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .pipeline import TunnelVentPipeline
from .section_acl_pruner import OperatorAclContext, PlanAclDescriptor
from .smoke_rev_resolver import RevisionEditionNode
from .tunnel_ground_check import GroundingEvidenceItem
from .tunnel_rag_eval import EvalQueryCase
from .vent_clause_fuser import ClauseCandidate, FuseQuerySpec
from .vent_edition_vault import EditionTransitionRequest
from .vent_wal_store import StaleVersionError

ROUTES_MANIFEST: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and vault config_hash status"},
    {"method": "GET", "path": "/routes", "description": "Available HTTP JSON endpoints"},
    {"method": "GET", "path": "/api/v1/editions", "description": "Current SOP edition inventory and WAL version"},
    {"method": "GET", "path": "/api/v1/ledger/entries", "description": "Hash-chained citation and refusal ledger"},
    {"method": "POST", "path": "/api/v1/vent/ask", "description": "Multi-turn or single-turn tunnel ventilation RAG query"},
    {"method": "POST", "path": "/api/v1/acl/prune", "description": "Pre-retrieval tunnel bore/section/role ACL pruning"},
    {"method": "POST", "path": "/api/v1/revisions/resolve", "description": "SOP revision-chain DAG cycle break and UTC window check"},
    {"method": "POST", "path": "/api/v1/clauses/fuse", "description": "BM25 + dense RRF rank fusion"},
    {"method": "POST", "path": "/api/v1/grounding/verify", "description": "Sentence-level grounding and Helmholtz OOD check"},
    {"method": "POST", "path": "/api/v1/editions/transition", "description": "WAL optimistic-lock SOP publish/supersede/revoke"},
    {"method": "POST", "path": "/api/v1/ledger/export", "description": "Atomic temp-file fsync + os.replace JSON ledger export"},
    {"method": "POST", "path": "/api/v1/eval/run", "description": "Offline Recall@k, NDCG@k, MRR and grounding evaluation"},
)


class BadRequestError(ValueError):
    """Raised when an HTTP request fails JSON or parameter validation."""


class TunnelVentHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared TunnelVentPipeline instance."""

    def __init__(
        self,
        server_address: Tuple[str, int],
        pipeline: TunnelVentPipeline,
        export_dir: Path,
    ) -> None:
        self.pipeline = pipeline
        self.export_dir = export_dir
        super().__init__(server_address, TunnelVentRequestHandler)


class TunnelVentRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for all tunnel_vent_rag routes."""

    server_version = "TunnelVentRagHTTP/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
        return

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise BadRequestError("Missing Content-Length header.")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise BadRequestError("Invalid Content-Length header.") from exc
        if length <= 0 or length > 2_000_000:
            raise BadRequestError("Request body must be between 1 and 2000000 bytes.")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise BadRequestError("JSON body must be an object.")
        return parsed

    def do_GET(self) -> None:
        pipeline: TunnelVentPipeline = self.server.pipeline  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]

        if path == "/healthz":
            inv = pipeline.vault.inventory()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "tunnel_vent_rag",
                    "vault_version": inv.version,
                    "config_hash": inv.config_hash,
                    "degraded_fallback": inv.degraded_fallback,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTES_MANIFEST)})
            return

        if path == "/api/v1/editions":
            inv = pipeline.vault.inventory()
            self._send_json(
                HTTPStatus.OK,
                {
                    "inventory": inv.to_dict(),
                    "events": pipeline.vault.list_audit_events(),
                },
            )
            return

        if path == "/api/v1/ledger/entries":
            entries = [e.to_dict() for e in pipeline.cite_ledger.list_entries()]
            verify = pipeline.cite_ledger.verify_chain().to_dict()
            summary = pipeline.cite_ledger.summarize().to_dict()
            self._send_json(
                HTTPStatus.OK,
                {"verification": verify, "summary": summary, "entries": entries},
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}", "code": "NOT_FOUND"})

    def do_POST(self) -> None:
        pipeline: TunnelVentPipeline = self.server.pipeline  # type: ignore[attr-defined]
        export_dir: Path = self.server.export_dir  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]

        try:
            body = self._read_json_body()
            if path == "/api/v1/vent/ask":
                self._handle_ask(pipeline, body)
            elif path == "/api/v1/acl/prune":
                self._handle_acl_prune(pipeline, body)
            elif path == "/api/v1/revisions/resolve":
                self._handle_revisions_resolve(pipeline, body)
            elif path == "/api/v1/clauses/fuse":
                self._handle_clauses_fuse(pipeline, body)
            elif path == "/api/v1/grounding/verify":
                self._handle_grounding_verify(pipeline, body)
            elif path == "/api/v1/editions/transition":
                self._handle_edition_transition(pipeline, body)
            elif path == "/api/v1/ledger/export":
                self._handle_ledger_export(pipeline, export_dir, body)
            elif path == "/api/v1/eval/run":
                self._handle_eval_run(pipeline, body)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}", "code": "NOT_FOUND"})
        except BadRequestError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "BAD_REQUEST"})
        except StaleVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "code": "STALE_VERSION",
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "BAD_REQUEST"})

    def _parse_operator(self, body: Dict[str, Any]) -> OperatorAclContext:
        op_raw = body.get("operator")
        if not isinstance(op_raw, dict):
            raise BadRequestError("'operator' object is required.")
        clearance = op_raw.get("clearance_level", 1)
        if not isinstance(clearance, int) or isinstance(clearance, bool) or clearance < 0:
            raise BadRequestError("'clearance_level' must be a non-negative integer.")
        return OperatorAclContext(
            operator_id=str(op_raw.get("operator_id", "")),
            shift_role=str(op_raw.get("shift_role", "")),
            clearance_level=clearance,
            allowed_bores=tuple(str(x) for x in op_raw.get("allowed_bores", ())),
            allowed_sections=tuple(str(x) for x in op_raw.get("allowed_sections", ())),
            allowed_cross_passages=tuple(str(x) for x in op_raw.get("allowed_cross_passages", ())),
        )

    def _handle_ask(self, pipeline: TunnelVentPipeline, body: Dict[str, Any]) -> None:
        op = self._parse_operator(body)
        if not op.operator_id or not op.shift_role:
            raise BadRequestError("operator_id and shift_role are required.")
        as_of = str(body.get("as_of_utc", "2026-06-15T06:30:00Z"))
        top_k = int(body.get("top_k", 4))
        turns = body.get("turns")
        if turns is not None:
            if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t.strip() for t in turns):
                raise BadRequestError("'turns' must be a non-empty list of strings.")
            res = pipeline.ask_conversation(turns=turns, operator=op, as_of_utc=as_of, top_k=top_k)
            self._send_json(HTTPStatus.OK, res)
            return
        query = body.get("query")
        if not isinstance(query, str) or not query.strip():
            raise BadRequestError("'query' or 'turns' is required.")
        request_id = body.get("request_id")
        if request_id is not None and (not isinstance(request_id, str) or not request_id.strip()):
            raise BadRequestError("'request_id' must be a non-empty string when supplied.")
        res, _ = pipeline.ask_turn(
            query=query,
            operator=op,
            as_of_utc=as_of,
            top_k=top_k,
            request_id=request_id,
        )
        self._send_json(HTTPStatus.OK, res)

    def _handle_acl_prune(self, pipeline: TunnelVentPipeline, body: Dict[str, Any]) -> None:
        op = self._parse_operator(body)
        snap = pipeline.wal_store.load_snapshot()
        plans_raw = body.get("plans") or snap.editions
        descriptors = [
            PlanAclDescriptor(
                plan_id=str(p["plan_id"]),
                section_id=str(p.get("section_id", "")),
                bore=str(p.get("bore", "")),
                cross_passages=tuple(str(x) for x in p.get("cross_passages", ())),
                required_clearance=int(p.get("required_clearance", 1)),
                allowed_roles=tuple(str(x) for x in p.get("allowed_roles", ())),
                tags=tuple(str(x) for x in p.get("tags", ())),
            )
            for p in plans_raw
        ]
        result = pipeline.acl_pruner.prune(op, descriptors, config_hash=snap.config_hash)
        self._send_json(HTTPStatus.OK, result.to_dict())

    def _handle_revisions_resolve(self, pipeline: TunnelVentPipeline, body: Dict[str, Any]) -> None:
        as_of = str(body.get("as_of_utc", ""))
        if not as_of:
            raise BadRequestError("'as_of_utc' is required.")
        snap = pipeline.wal_store.load_snapshot()
        raw_eds = body.get("editions") or snap.editions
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
            for ed in raw_eds
        ]
        res = pipeline.rev_resolver.resolve(nodes, as_of_utc=as_of, config_hash=snap.config_hash)
        self._send_json(HTTPStatus.OK, res.to_dict())

    def _handle_clauses_fuse(self, pipeline: TunnelVentPipeline, body: Dict[str, Any]) -> None:
        qtext = body.get("query_text")
        if not isinstance(qtext, str) or not qtext.strip():
            raise BadRequestError("'query_text' is required.")
        cands_raw = body.get("candidates")
        if not isinstance(cands_raw, list):
            raise BadRequestError("'candidates' list is required.")
        cands = [
            ClauseCandidate(
                clause_id=str(c["clause_id"]),
                plan_id=str(c.get("plan_id", "MANUAL")),
                edition_version=int(c.get("edition_version", 1)),
                section_id=str(c.get("section_id", "")),
                bore=str(c.get("bore", "")),
                hazard_mode=str(c.get("hazard_mode", "")),
                action_text=str(c["action_text"]),
                fan_ids=tuple(str(f) for f in c.get("fan_ids", ())),
                ips_weight=float(c.get("ips_weight", 1.0)),
            )
            for c in cands_raw
        ]
        spec = FuseQuerySpec(
            query_text=qtext,
            search_terms=tuple(str(t) for t in body.get("search_terms", ())),
            top_k=int(body.get("top_k", 5)),
            sparse_scale=float(body.get("sparse_scale", 1.0)),
            dense_scale=float(body.get("dense_scale", 1.0)),
        )
        res = pipeline.fuser.fuse(spec, cands)
        self._send_json(HTTPStatus.OK, res.to_dict())

    def _handle_grounding_verify(self, pipeline: TunnelVentPipeline, body: Dict[str, Any]) -> None:
        qtext = body.get("query_text")
        if not isinstance(qtext, str) or not qtext.strip():
            raise BadRequestError("'query_text' is required.")
        ev_raw = body.get("evidence_items")
        if not isinstance(ev_raw, list):
            raise BadRequestError("'evidence_items' list is required.")
        items = [
            GroundingEvidenceItem(
                clause_id=str(e["clause_id"]),
                plan_id=str(e["plan_id"]),
                edition_version=int(e.get("edition_version", 1)),
                section_id=str(e.get("section_id", "")),
                bore=str(e.get("bore", "")),
                action_text=str(e["action_text"]),
                fan_ids=tuple(str(f) for f in e.get("fan_ids", ())),
                wind_speed_mps=float(e.get("wind_speed_mps", 0.0)),
                direction=str(e.get("direction", "forward")),
                damper_state=str(e.get("damper_state", "open")),
                bm25_raw=float(e.get("bm25_raw", 1.0)),
                dense_raw=float(e.get("dense_raw", 0.3)),
                rrf_score=float(e.get("rrf_score", 0.03)),
            )
            for e in ev_raw
        ]
        report = pipeline.ground_checker.verify(
            query_text=qtext,
            evidence_items=items,
            candidate_draft=body.get("candidate_draft"),
        )
        self._send_json(HTTPStatus.OK, report.to_dict())

    def _handle_edition_transition(self, pipeline: TunnelVentPipeline, body: Dict[str, Any]) -> None:
        action = body.get("action")
        plan_id = body.get("plan_id")
        expected_version = body.get("expected_version")
        if not isinstance(action, str) or not isinstance(plan_id, str) or not plan_id.strip():
            raise BadRequestError("'action' and 'plan_id' are required.")
        if not isinstance(expected_version, int) or isinstance(expected_version, bool):
            raise BadRequestError("'expected_version' integer is required.")
        res = pipeline.transition_edition(
            EditionTransitionRequest(
                action=action,
                plan_id=plan_id,
                expected_version=expected_version,
                plan_payload=body.get("plan_payload"),
                supersedes_plan_id=body.get("supersedes_plan_id"),
            )
        )
        self._send_json(HTTPStatus.OK, res.to_dict())

    def _handle_ledger_export(self, pipeline: TunnelVentPipeline, export_dir: Path, body: Dict[str, Any]) -> None:
        filename = str(body.get("filename", "jetfan_cite_ledger.json")).strip()
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise BadRequestError("Invalid export filename.")
        receipt = pipeline.export_ledger(export_dir / filename)
        self._send_json(HTTPStatus.OK, receipt.to_dict())

    def _handle_eval_run(self, pipeline: TunnelVentPipeline, body: Dict[str, Any]) -> None:
        k = int(body.get("k", 5))
        cases_raw = body.get("cases")
        if cases_raw is not None:
            if not isinstance(cases_raw, list):
                raise BadRequestError("'cases' must be a list.")
            report = pipeline.run_eval(cases_payload=cases_raw, k=k)
        else:
            report = pipeline.run_eval(k=k)
        self._send_json(HTTPStatus.OK, report.to_dict())


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: Optional[str] = None,
    export_dir: Optional[str] = None,
) -> TunnelVentHttpServer:
    pipeline = TunnelVentPipeline(db_path=db_path)
    exp_dir = Path(
        export_dir
        or os.environ.get("TUNNEL_VENT_EXPORT_DIR", str(Path(tempfile.gettempdir()) / "tunnel_vent_exports"))
    )
    return TunnelVentHttpServer((host, port), pipeline=pipeline, export_dir=exp_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tunnel ventilation RAG HTTP server.")
    parser.add_argument("--host", default=os.environ.get("TUNNEL_VENT_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TUNNEL_VENT_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("TUNNEL_VENT_DB_PATH"))
    parser.add_argument("--export-dir", default=os.environ.get("TUNNEL_VENT_EXPORT_DIR"))
    args = parser.parse_args()

    srv = create_server(host=args.host, port=args.port, db_path=args.db_path, export_dir=args.export_dir)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
