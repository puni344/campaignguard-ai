"""Phase 3: Transactional SQLite review & manual override store with server-bound principals and full snapshots."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PERMITTED_ROLES = {"analyst", "marketing_manager", "compliance_lead", "admin"}
TRANSITIONS: dict[str | None, set[str]] = {
    None: {"APPROVED", "REJECTED", "NEEDS_INFO"},
    "NEEDS_INFO": {"APPROVED", "REJECTED", "NEEDS_INFO"},
    "APPROVED": set(),
    "REJECTED": set(),
}


class ReviewConflictError(ValueError):
    """Raised on stale/superseded certificates or invalid concurrent state transitions."""


class ReviewAuthorizationError(PermissionError):
    """Raised when server-side authentication or principal role authorization fails."""


def resolve_server_principal(x_reviewer_token: str | None) -> tuple[bool, dict[str, str]]:
    """Bind reviewer identity & role strictly from server configuration, never request body role claims.

    Returns (auth_enforced, principal_dict).
    Supported env configuration:
      - CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON: '{"tok_1": {"principal": "carol", "role": "compliance_lead"}, ...}'
      - CAMPAIGNGUARD_REVIEW_TOKEN: single fallback demo token mapped to role 'marketing_manager' ONLY (never admin).
    When neither is set, local demo mode is active with explicit local_demo_only restriction.
    """
    raw_map = os.environ.get("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", "").strip()
    if raw_map:
        principals = json.loads(raw_map)
        if not x_reviewer_token or x_reviewer_token not in principals:
            raise ReviewAuthorizationError("Missing or invalid X-Reviewer-Token for configured server principal registry.")
        entry = principals[x_reviewer_token]
        role = str(entry.get("role") or "")
        if role not in PERMITTED_ROLES:
            raise ReviewAuthorizationError(f"Server registry contains invalid role {role!r}.")
        return True, {
            "principal": str(entry.get("principal") or "unknown_principal"),
            "role": role,
            "auth_mode": "SERVER_PRINCIPAL_TOKEN",
        }

    single_tok = os.environ.get("CAMPAIGNGUARD_REVIEW_TOKEN", "").strip()
    if single_tok:
        if not x_reviewer_token or x_reviewer_token != single_tok:
            raise ReviewAuthorizationError("Missing or invalid X-Reviewer-Token.")
        # Never elevate a shared fallback token to admin/compliance_lead
        return True, {
            "principal": "token_marketing_manager",
            "role": "marketing_manager",
            "auth_mode": "SHARED_TOKEN_RESTRICTED_DEMO",
        }

    return False, {
        "principal": "local_demo_user",
        "role": "marketing_manager",
        "auth_mode": "LOCAL_DEMO_UNAUTHENTICATED",
    }


class PersistentReviewStore:
    """SQLite-backed transactional certificate snapshot registry, review log & authorized override store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire an immediate exclusive SQLite write lock to prevent concurrent races."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @contextlib.contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with contextlib.closing(sqlite3.connect(str(self.db_path), timeout=15.0)) as conn:
            conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS analyzed_certificates (
                    request_id TEXT NOT NULL,
                    certificate_digest TEXT NOT NULL,
                    certificate_version INTEGER NOT NULL,
                    disposition TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    certificate_json TEXT NOT NULL,
                    is_superseded INTEGER NOT NULL DEFAULT 0,
                    superseded_by_digest TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (request_id, certificate_digest),
                    UNIQUE (request_id, certificate_version)
                );
                CREATE TABLE IF NOT EXISTS review_decisions (
                    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    certificate_digest TEXT NOT NULL,
                    certificate_version INTEGER NOT NULL,
                    reviewer TEXT NOT NULL,
                    reviewer_role TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    auth_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (request_id, certificate_digest)
                        REFERENCES analyzed_certificates (request_id, certificate_digest)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_terminal_review_per_digest
                    ON review_decisions (request_id, certificate_digest)
                    WHERE decision IN ('APPROVED', 'REJECTED');
                CREATE TABLE IF NOT EXISTS authorized_manual_overrides (
                    override_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    ad_id TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    source_ids_json TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    principal TEXT NOT NULL,
                    principal_role TEXT NOT NULL,
                    auth_mode TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(analyzed_certificates)").fetchall()}
            if "certificate_json" not in cols:
                conn.execute("ALTER TABLE analyzed_certificates ADD COLUMN certificate_json TEXT NOT NULL DEFAULT '{}'")
            if "is_superseded" not in cols:
                conn.execute("ALTER TABLE analyzed_certificates ADD COLUMN is_superseded INTEGER NOT NULL DEFAULT 0")
            if "superseded_by_digest" not in cols:
                conn.execute("ALTER TABLE analyzed_certificates ADD COLUMN superseded_by_digest TEXT")
            conn.commit()

    def register_certificate(
        self,
        request_id: str,
        certificate_digest: str,
        disposition: str,
        execution_mode: str,
        certificate_snapshot: dict[str, Any],
        expected_override_watermark: int | None = None,
    ) -> int:
        """Atomically persist complete certificate snapshot, assign monotonic version & guard against override TOCTOU."""
        now = datetime.now(UTC).isoformat()
        snap_json = json.dumps(certificate_snapshot, sort_keys=True)
        with self._write_tx() as conn:
            ov_row = conn.execute(
                "SELECT COALESCE(MAX(override_id), 0) AS max_ov FROM authorized_manual_overrides WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            cur_ov = int(ov_row["max_ov"]) if ov_row else 0
            stale_due_to_concurrent_override = (
                expected_override_watermark is not None and cur_ov != expected_override_watermark
            )

            row = conn.execute(
                "SELECT COALESCE(MAX(certificate_version), 0) AS max_v FROM analyzed_certificates WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            next_ver = int(row["max_v"]) + 1 if row else 1

            existing = conn.execute(
                "SELECT certificate_version, is_superseded FROM analyzed_certificates WHERE request_id = ? AND certificate_digest = ?",
                (request_id, certificate_digest),
            ).fetchone()

            if not stale_due_to_concurrent_override:
                conn.execute(
                    """
                    UPDATE analyzed_certificates
                    SET is_superseded = 1, superseded_by_digest = ?
                    WHERE request_id = ? AND is_superseded = 0 AND certificate_digest != ?
                    """,
                    (certificate_digest, request_id, certificate_digest),
                )

            if existing is not None:
                if int(existing["is_superseded"]) == 1 and not stale_due_to_concurrent_override:
                    conn.execute(
                        """
                        UPDATE analyzed_certificates
                        SET certificate_version = ?, is_superseded = 0, superseded_by_digest = NULL,
                            disposition = ?, execution_mode = ?, certificate_json = ?
                        WHERE request_id = ? AND certificate_digest = ?
                        """,
                        (next_ver, disposition, execution_mode, snap_json, request_id, certificate_digest),
                    )
                    return next_ver
                return int(existing["certificate_version"])

            conn.execute(
                """
                INSERT INTO analyzed_certificates
                    (request_id, certificate_digest, certificate_version, disposition, execution_mode, certificate_json, is_superseded, superseded_by_digest, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    request_id,
                    certificate_digest,
                    next_ver,
                    disposition,
                    execution_mode,
                    snap_json,
                    1 if stale_due_to_concurrent_override else 0,
                    now,
                ),
            )
            return next_ver

    def submit_review(
        self,
        request_id: str,
        certificate_digest: str,
        principal: str,
        principal_role: str,
        auth_mode: str,
        decision: str,
        notes: str,
    ) -> dict[str, Any]:
        if principal_role not in PERMITTED_ROLES:
            raise ReviewAuthorizationError(f"Unsupported server role: {principal_role!r}")

        now = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            cert_row = conn.execute(
                "SELECT certificate_version, disposition, is_superseded FROM analyzed_certificates WHERE request_id = ? AND certificate_digest = ?",
                (request_id, certificate_digest),
            ).fetchone()
            if cert_row is None:
                raise ReviewConflictError(
                    f"No analyzed certificate found for request_id={request_id!r} with digest={certificate_digest!r}."
                )
            if int(cert_row["is_superseded"]) == 1:
                raise ReviewConflictError(
                    f"Certificate digest {certificate_digest[:12]} for {request_id!r} has been superseded by a newer analysis/override."
                )
            max_row = conn.execute(
                "SELECT MAX(certificate_version) AS max_v FROM analyzed_certificates WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if max_row and int(cert_row["certificate_version"]) < int(max_row["max_v"]):
                raise ReviewConflictError(
                    f"Certificate version v{cert_row['certificate_version']} is stale (< v{max_row['max_v']})."
                )

            if cert_row["disposition"] in (
                "HUMAN_REVIEW_REQUIRED",
                "INSUFFICIENT_EVIDENCE",
                "NO_FEASIBLE_ALLOCATION",
                "PROCESSING_FAILED",
            ) and decision == "APPROVED":
                if principal_role not in ("compliance_lead", "admin"):
                    raise ReviewAuthorizationError(
                        f"Approving {cert_row['disposition']} certificates requires server-authenticated role 'compliance_lead' or 'admin'."
                    )

            latest_rev = conn.execute(
                """
                SELECT decision FROM review_decisions
                WHERE request_id = ? AND certificate_digest = ?
                ORDER BY review_id DESC LIMIT 1
                """,
                (request_id, certificate_digest),
            ).fetchone()
            cur_state = str(latest_rev["decision"]) if latest_rev else None
            if decision not in TRANSITIONS[cur_state]:
                raise ReviewConflictError(
                    f"Invalid review transition {cur_state!r} -> {decision!r} on digest {certificate_digest[:12]}."
                )

            cur = conn.execute(
                """
                INSERT INTO review_decisions
                    (request_id, certificate_digest, certificate_version, reviewer, reviewer_role, decision, notes, auth_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    certificate_digest,
                    int(cert_row["certificate_version"]),
                    principal,
                    principal_role,
                    decision,
                    notes,
                    auth_mode,
                    now,
                ),
            )
            return {
                "review_id": cur.lastrowid,
                "request_id": request_id,
                "certificate_digest": certificate_digest,
                "certificate_version": int(cert_row["certificate_version"]),
                "reviewer": principal,
                "reviewer_role": principal_role,
                "decision": decision,
                "notes": notes,
                "auth_mode": auth_mode,
                "created_at": now,
            }

    def submit_manual_override(
        self,
        request_id: str,
        ad_id: str,
        scope_id: str,
        action: str,
        source_ids: list[str],
        rationale: str,
        principal: str,
        principal_role: str,
        auth_mode: str,
    ) -> dict[str, Any]:
        """Authorized manual exclusion/waiver workflow: requires compliance_lead/admin & invalidates active certs."""
        if principal_role not in ("compliance_lead", "admin") or auth_mode == "LOCAL_DEMO_UNAUTHENTICATED":
            raise ReviewAuthorizationError(
                "Manual overrides require server-authenticated 'compliance_lead' or 'admin' credentials."
            )
        if not source_ids or not rationale.strip():
            raise ReviewConflictError("Manual override must cite non-empty source_ids and rationale.")
        if action not in ("EXCLUDE", "WAIVE_EXCLUSION"):
            raise ReviewConflictError(f"Invalid override action: {action!r}")

        now = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE analyzed_certificates
                SET is_superseded = 1
                WHERE request_id = ? AND is_superseded = 0
                """,
                (request_id,),
            )
            cur = conn.execute(
                """
                INSERT INTO authorized_manual_overrides
                    (request_id, ad_id, scope_id, action, source_ids_json, rationale, principal, principal_role, auth_mode, active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (request_id, ad_id, scope_id, action, json.dumps(source_ids), rationale.strip(), principal, principal_role, auth_mode, now),
            )
            return {
                "override_id": cur.lastrowid,
                "request_id": request_id,
                "ad_id": ad_id,
                "scope_id": scope_id,
                "action": action,
                "source_ids": source_ids,
                "principal": principal,
                "principal_role": principal_role,
                "auth_mode": auth_mode,
                "created_at": now,
                "prior_certificates_invalidated": True,
            }

    def get_active_overrides_with_watermark(self, request_id: str) -> tuple[list[dict[str, Any]], int]:
        with self._read_conn() as conn:
            ov_row = conn.execute(
                "SELECT COALESCE(MAX(override_id), 0) AS max_ov FROM authorized_manual_overrides WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            rows = conn.execute(
                "SELECT * FROM authorized_manual_overrides WHERE request_id = ? AND active = 1 ORDER BY override_id",
                (request_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["source_ids"] = json.loads(d.pop("source_ids_json"))
            out.append(d)
        return out, int(ov_row["max_ov"]) if ov_row else 0

    def get_active_overrides(self, request_id: str) -> list[dict[str, Any]]:
        out, _wm = self.get_active_overrides_with_watermark(request_id)
        return out

    def get_certificate_snapshot(self, request_id: str, certificate_digest: str) -> dict[str, Any] | None:
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM analyzed_certificates WHERE request_id = ? AND certificate_digest = ?",
                (request_id, certificate_digest),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["certificate"] = json.loads(d.pop("certificate_json"))
        return d

    def list_reviews(self, request_id: str | None = None) -> list[dict[str, Any]]:
        with self._read_conn() as conn:
            if request_id:
                rows = conn.execute(
                    "SELECT * FROM review_decisions WHERE request_id = ? ORDER BY review_id",
                    (request_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM review_decisions ORDER BY review_id").fetchall()
        return [dict(r) for r in rows]
