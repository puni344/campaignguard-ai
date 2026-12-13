"""Phase 2 Fix #7: Persistent SQLite review store binding reviews to certificate digests and transitions."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PERMITTED_ROLES = {"analyst", "marketing_manager", "compliance_lead", "admin"}
TRANSITIONS: dict[str | None, set[str]] = {
    None: {"APPROVED", "REJECTED", "NEEDS_INFO"},
    "NEEDS_INFO": {"APPROVED", "REJECTED", "NEEDS_INFO"},
    "APPROVED": set(),  # Terminal per digest — requires a new certificate_digest to supersede
    "REJECTED": set(),  # Terminal per digest
}


class ReviewConflictError(ValueError):
    """Raised when a review attempts an invalid state transition or targets an unknown/stale certificate."""


class ReviewAuthorizationError(PermissionError):
    """Raised when reviewer identity/role/token lacks authority for the requested action."""


class PersistentReviewStore:
    """SQLite-backed immutable certificate registry & review decision log."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analyzed_certificates (
                    request_id TEXT NOT NULL,
                    certificate_digest TEXT NOT NULL,
                    certificate_version INTEGER NOT NULL,
                    disposition TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (request_id, certificate_digest)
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
                """
            )

    def register_certificate(
        self,
        request_id: str,
        certificate_digest: str,
        disposition: str,
        execution_mode: str,
    ) -> int:
        """Persist certificate snapshot and assign a monotonic version per request_id."""
        now = datetime.now(UTC).isoformat()
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT certificate_version FROM analyzed_certificates WHERE request_id = ? AND certificate_digest = ?",
                (request_id, certificate_digest),
            ).fetchone()
            if existing is not None:
                return int(existing["certificate_version"])
            row = conn.execute(
                "SELECT COALESCE(MAX(certificate_version), 0) AS max_v FROM analyzed_certificates WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            next_ver = int(row["max_v"]) + 1 if row else 1
            conn.execute(
                """
                INSERT INTO analyzed_certificates
                    (request_id, certificate_digest, certificate_version, disposition, execution_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (request_id, certificate_digest, next_ver, disposition, execution_mode, now),
            )
            return next_ver

    def submit_review(
        self,
        request_id: str,
        certificate_digest: str,
        reviewer: str,
        reviewer_role: str,
        decision: str,
        notes: str,
        auth_enforced: bool,
        token_valid: bool,
    ) -> dict[str, Any]:
        if reviewer_role not in PERMITTED_ROLES:
            raise ReviewAuthorizationError(f"Unsupported reviewer role: {reviewer_role!r}")
        if not reviewer.strip():
            raise ReviewAuthorizationError("Reviewer identifier cannot be empty.")
        if auth_enforced and not token_valid:
            raise ReviewAuthorizationError("Missing or invalid X-Reviewer-Token.")

        now = datetime.now(UTC).isoformat()
        with self._conn() as conn:
            cert_row = conn.execute(
                "SELECT certificate_version, disposition FROM analyzed_certificates WHERE request_id = ? AND certificate_digest = ?",
                (request_id, certificate_digest),
            ).fetchone()
            if cert_row is None:
                raise ReviewConflictError(
                    f"No analyzed certificate found for request_id={request_id!r} with digest={certificate_digest!r}."
                )
            if cert_row["disposition"] == "HUMAN_REVIEW_REQUIRED" and decision == "APPROVED":
                if reviewer_role not in ("compliance_lead", "admin"):
                    raise ReviewAuthorizationError(
                        "Approving HUMAN_REVIEW_REQUIRED certificates requires role 'compliance_lead' or 'admin'."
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

            auth_mode = "TOKEN_ENFORCED" if auth_enforced else "UNAUTHENTICATED_LOCAL_DEV"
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
                    reviewer.strip(),
                    reviewer_role,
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
                "reviewer": reviewer.strip(),
                "reviewer_role": reviewer_role,
                "decision": decision,
                "notes": notes,
                "auth_mode": auth_mode,
                "created_at": now,
            }

    def list_reviews(self, request_id: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if request_id:
                rows = conn.execute(
                    "SELECT * FROM review_decisions WHERE request_id = ? ORDER BY review_id",
                    (request_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM review_decisions ORDER BY review_id").fetchall()
        return [dict(r) for r in rows]
