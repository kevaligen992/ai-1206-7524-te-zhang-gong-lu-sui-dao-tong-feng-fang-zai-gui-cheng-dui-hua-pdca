"""SQLite WAL optimistic-lock storage for tunnel ventilation SOP editions with path fallback."""

import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


class StaleVersionError(RuntimeError):
    """Raised when a transition's expected_version does not match the committed WAL version."""

    def __init__(self, expected_version: int, actual_version: int, action: str) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.action = action
        super().__init__(
            f"Stale expected_version={expected_version} during {action}; current version is {actual_version}."
        )


@dataclass(frozen=True)
class WalStoreSnapshot:
    """Consistent snapshot returned by VentWalStore reads and mutations."""

    version: int
    config_hash: str
    editions: Tuple[Dict[str, object], ...]
    acl_policy: Dict[str, object]
    degraded_fallback: bool
    fallback_reason: Optional[str]
    effective_db_path: str


def compute_config_hash(
    editions: Sequence[Mapping[str, object]],
    acl_policy: Mapping[str, object],
) -> str:
    """Compute a deterministic SHA-256 config fingerprint over editions and ACL policy."""
    ordered_editions = sorted(
        (dict(item) for item in editions),
        key=lambda item: str(item.get("plan_id", "")),
    )
    canonical = json.dumps(
        {"editions": ordered_editions, "acl_policy": acl_policy},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:24]


class VentWalStore:
    """SQLite WAL store with BEGIN IMMEDIATE optimistic locking and blocker-path fallback."""

    def __init__(
        self,
        db_path: str | os.PathLike[str],
        seed_editions: Sequence[Mapping[str, object]],
        seed_acl_policy: Mapping[str, object],
    ) -> None:
        self._requested_db_path = str(db_path)
        self._degraded_fallback = False
        self._fallback_reason: Optional[str] = None
        self._acl_policy = dict(seed_acl_policy)
        self._effective_db_path = self._prepare_db_path(Path(db_path))
        self._ensure_schema_and_seed(seed_editions, seed_acl_policy)

    @property
    def degraded_fallback(self) -> bool:
        return self._degraded_fallback

    @property
    def fallback_reason(self) -> Optional[str]:
        return self._fallback_reason

    @property
    def effective_db_path(self) -> str:
        return self._effective_db_path

    def _prepare_db_path(self, requested: Path) -> str:
        try:
            for parent in [requested.parent, *requested.parent.parents]:
                if parent.exists() and not parent.is_dir():
                    raise NotADirectoryError(f"Blocker file prevents creating parent directory: {parent}")
            requested.parent.mkdir(parents=True, exist_ok=True)
            if requested.exists() and requested.is_dir():
                raise IsADirectoryError(f"Requested DB path is a directory: {requested}")
            probe = sqlite3.connect(str(requested), timeout=5.0)
            probe.execute("PRAGMA journal_mode=WAL;")
            probe.close()
            return str(requested)
        except (OSError, sqlite3.Error) as exc:
            self._degraded_fallback = True
            self._fallback_reason = f"DB_PATH_UNWRITABLE_OR_BLOCKED:{type(exc).__name__}"
            path_digest = hashlib.sha256(str(requested).encode("utf-8")).hexdigest()[:12]
            fallback_dir = Path(tempfile.gettempdir()) / "tunnel_vent_rag_fallback"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            return str(fallback_dir / f"vault_{path_digest}_{os.getpid()}.sqlite3")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._effective_db_path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _ensure_schema_and_seed(
        self,
        seed_editions: Sequence[Mapping[str, object]],
        seed_acl_policy: Mapping[str, object],
    ) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    acl_policy_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sop_editions (
                    plan_id TEXT PRIMARY KEY,
                    edition_version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    section_id TEXT NOT NULL,
                    bore TEXT NOT NULL,
                    hazard_mode TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    plan_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

            existing = conn.execute("SELECT version FROM vault_meta WHERE id = 1").fetchone()
            if existing is None:
                now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                editions_copy = [dict(item) for item in seed_editions]
                for item in editions_copy:
                    conn.execute(
                        """
                        INSERT INTO sop_editions (
                            plan_id, edition_version, status, section_id, bore, hazard_mode, payload_json, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(item["plan_id"]),
                            int(item.get("edition_version", 1)),
                            str(item.get("status", "active")),
                            str(item.get("section_id", "")),
                            str(item.get("bore", "")),
                            str(item.get("hazard_mode", "")),
                            json.dumps(item, ensure_ascii=False, sort_keys=True),
                            now,
                        ),
                    )
                cfg_hash = compute_config_hash(editions_copy, seed_acl_policy)
                conn.execute(
                    """
                    INSERT INTO vault_meta (id, version, config_hash, acl_policy_json, updated_at)
                    VALUES (1, ?, ?, ?, ?)
                    """,
                    (1, cfg_hash, json.dumps(dict(seed_acl_policy), ensure_ascii=False, sort_keys=True), now),
                )
                conn.execute(
                    """
                    INSERT INTO vault_events (version, action, plan_id, config_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (1, "bootstrap", "*", cfg_hash, now),
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def load_snapshot(self) -> WalStoreSnapshot:
        conn = self._connect()
        try:
            meta = conn.execute("SELECT version, config_hash, acl_policy_json FROM vault_meta WHERE id = 1").fetchone()
            rows = conn.execute("SELECT payload_json FROM sop_editions ORDER BY plan_id ASC").fetchall()
            editions = tuple(json.loads(r["payload_json"]) for r in rows)
            acl_policy = json.loads(meta["acl_policy_json"])
            return WalStoreSnapshot(
                version=int(meta["version"]),
                config_hash=str(meta["config_hash"]),
                editions=editions,
                acl_policy=acl_policy,
                degraded_fallback=self._degraded_fallback,
                fallback_reason=self._fallback_reason,
                effective_db_path=self._effective_db_path,
            )
        finally:
            conn.close()

    def apply_edition_transition(
        self,
        *,
        expected_version: int,
        action: str,
        plan_id: str,
        plan_payload: Optional[Mapping[str, object]] = None,
        supersedes_plan_id: Optional[str] = None,
    ) -> WalStoreSnapshot:
        action_norm = action.strip().lower()
        if action_norm not in {"publish", "supersede", "revoke"}:
            raise ValueError(f"Unsupported edition action: {action!r}")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            meta = conn.execute("SELECT version, config_hash, acl_policy_json FROM vault_meta WHERE id = 1").fetchone()
            current_version = int(meta["version"])
            if expected_version != current_version:
                conn.execute("ROLLBACK")
                raise StaleVersionError(expected_version, current_version, action_norm)

            acl_policy = json.loads(meta["acl_policy_json"])
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            if action_norm in {"publish", "supersede"}:
                if not plan_payload:
                    conn.execute("ROLLBACK")
                    raise ValueError(f"Action {action_norm} requires plan_payload.")
                new_plan = dict(plan_payload)
                new_plan["plan_id"] = plan_id
                new_plan.setdefault("status", "active")
                if action_norm == "supersede" and supersedes_plan_id:
                    new_plan["supersedes_plan_id"] = supersedes_plan_id
                    old_row = conn.execute(
                        "SELECT payload_json FROM sop_editions WHERE plan_id = ?", (supersedes_plan_id,)
                    ).fetchone()
                    if old_row is None:
                        conn.execute("ROLLBACK")
                        raise KeyError(f"Target plan to supersede does not exist: {supersedes_plan_id}")
                    old_plan = json.loads(old_row["payload_json"])
                    old_plan["status"] = "superseded"
                    old_plan["superseded_by"] = plan_id
                    conn.execute(
                        "UPDATE sop_editions SET status = ?, payload_json = ?, updated_at = ? WHERE plan_id = ?",
                        ("superseded", json.dumps(old_plan, ensure_ascii=False, sort_keys=True), now, supersedes_plan_id),
                    )
                conn.execute(
                    """
                    INSERT INTO sop_editions (
                        plan_id, edition_version, status, section_id, bore, hazard_mode, payload_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(plan_id) DO UPDATE SET
                        edition_version = excluded.edition_version,
                        status = excluded.status,
                        section_id = excluded.section_id,
                        bore = excluded.bore,
                        hazard_mode = excluded.hazard_mode,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        plan_id,
                        int(new_plan.get("edition_version", 1)),
                        str(new_plan.get("status", "active")),
                        str(new_plan.get("section_id", "")),
                        str(new_plan.get("bore", "")),
                        str(new_plan.get("hazard_mode", "")),
                        json.dumps(new_plan, ensure_ascii=False, sort_keys=True),
                        now,
                    ),
                )
            elif action_norm == "revoke":
                row = conn.execute("SELECT payload_json FROM sop_editions WHERE plan_id = ?", (plan_id,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Target plan to revoke does not exist: {plan_id}")
                target_plan = json.loads(row["payload_json"])
                target_plan["status"] = "revoked"
                conn.execute(
                    "UPDATE sop_editions SET status = ?, payload_json = ?, updated_at = ? WHERE plan_id = ?",
                    ("revoked", json.dumps(target_plan, ensure_ascii=False, sort_keys=True), now, plan_id),
                )

            all_rows = conn.execute("SELECT payload_json FROM sop_editions ORDER BY plan_id ASC").fetchall()
            all_editions = tuple(json.loads(r["payload_json"]) for r in all_rows)
            new_version = current_version + 1
            new_hash = compute_config_hash(all_editions, acl_policy)

            conn.execute(
                "UPDATE vault_meta SET version = ?, config_hash = ?, updated_at = ? WHERE id = 1",
                (new_version, new_hash, now),
            )
            conn.execute(
                "INSERT INTO vault_events (version, action, plan_id, config_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (new_version, action_norm, plan_id, new_hash, now),
            )
            conn.execute("COMMIT")

            return WalStoreSnapshot(
                version=new_version,
                config_hash=new_hash,
                editions=all_editions,
                acl_policy=acl_policy,
                degraded_fallback=self._degraded_fallback,
                fallback_reason=self._fallback_reason,
                effective_db_path=self._effective_db_path,
            )
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def list_events(self) -> List[Dict[str, object]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT seq_id, version, action, plan_id, config_hash, created_at FROM vault_events ORDER BY seq_id ASC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
