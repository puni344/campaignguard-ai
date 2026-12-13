"""Parameterised, strictly read-only (?mode=ro) SQLite repository with case ownership guarantees."""

from __future__ import annotations

import contextlib
import csv
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..domain.types import AnalysisRequest, Objective, parse_finite_decimal


class ReadOnlySQLiteRepo:
    """Provides strictly case-scoped, cutoff-enforced, read-only database access."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir).resolve()
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.data_dir}")

    @contextlib.contextmanager
    def _connect_ro(self, db_name: str) -> Iterator[sqlite3.Connection]:
        db_path = (self.data_dir / db_name).resolve()
        if not db_path.is_relative_to(self.data_dir):
            raise PermissionError(f"Path traversal blocked: {db_name}")
        if not db_path.exists():
            raise FileNotFoundError(f"Missing SQLite DB: {db_path}")
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def load_requests(self, filename: str = "requests.csv") -> list[AnalysisRequest]:
        path = (self.data_dir / filename).resolve()
        if not path.is_relative_to(self.data_dir):
            raise PermissionError(f"Path traversal blocked: {filename}")
        reqs: list[AnalysisRequest] = []
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                ov = parse_finite_decimal(row["outcome_value_usd"]) if row.get("outcome_value_usd", "").strip() else None
                ic = parse_finite_decimal(row["incentive_cost_usd"]) if row.get("incentive_cost_usd", "").strip() else None
                reqs.append(
                    AnalysisRequest(
                        request_id=row["case_id"].strip(),
                        campaign_id=row["campaign_id"].strip(),
                        question=row["question"].strip(),
                        as_of=row["as_of"].strip(),
                        decision_deadline=row["decision_deadline"].strip(),
                        budget_usd=parse_finite_decimal(row["budget_usd"], "budget_usd"),
                        objective=Objective(row["objective"].strip()),
                        success_event=row["success_event"].strip(),
                        outcome_value_usd=ov,
                        incentive_cost_usd=ic,
                        secondary_metric=row["secondary_metric"].strip(),
                        secondary_operator=row["secondary_operator"].strip(),
                        secondary_limit_pct=parse_finite_decimal(row["secondary_limit_pct"], "secondary_limit_pct"),
                    )
                )
        return reqs

    def get_campaign_brief(self, campaign_id: str) -> str:
        briefs_dir = self.data_dir / "campaign_briefs"
        if not briefs_dir.exists():
            raise FileNotFoundError(f"Missing campaign_briefs directory in {self.data_dir}")
        for p in sorted(briefs_dir.glob("*.md")):
            txt = p.read_text(encoding="utf-8")
            if f"`{campaign_id}`" in txt:
                return txt
        raise KeyError(f"Unknown campaign_id: {campaign_id!r}")

    def get_scopes(self, request_id: str) -> list[dict[str, Any]]:
        with self._connect_ro("case_scopes.sqlite") as conn:
            rows = conn.execute("SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (request_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_deliveries(
        self,
        request_id: str,
        as_of: str,
        scope_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        sids = scope_ids if scope_ids is not None else [s["scope_id"] for s in self.get_scopes(request_id)]
        if not sids:
            return []
        ph = ",".join("?" * len(sids))
        with self._connect_ro("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                tuple(sids) + (as_of,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ads(
        self,
        request_id: str,
        campaign_id: str,
        as_of: str,
        deliveries: list[dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        delivs = deliveries if deliveries is not None else self.get_deliveries(request_id, as_of)
        d_aids = {d["ad_id"] for d in delivs}
        with self._connect_ro("ads.sqlite") as conn:
            rows = conn.execute("SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign'", (campaign_id,)).fetchall()
            extra = []
            if d_aids:
                ph = ",".join("?" * len(d_aids))
                extra = conn.execute(
                    f"SELECT * FROM ads WHERE ad_id IN ({ph}) AND ad_source = 'campaign'",
                    tuple(sorted(d_aids)),
                ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in list(rows) + list(extra):
            d = dict(r)
            mp = d.get("media_path") or ""
            d["media_paths"] = [line.strip() for line in mp.splitlines() if line.strip()]
            out[d["ad_id"]] = d
        return out

    def get_outcome_reports(
        self,
        request_id: str,
        as_of: str,
        delivery_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        dids = delivery_ids if delivery_ids is not None else [d["delivery_id"] for d in self.get_deliveries(request_id, as_of)]
        if not dids:
            return []
        ph = ",".join("?" * len(dids))
        with self._connect_ro("outcome_reports.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ? ORDER BY delivery_id, reported_on, report_id",
                tuple(dids) + (as_of,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_secondary_reports(
        self,
        request_id: str,
        as_of: str,
        delivery_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        dids = delivery_ids if delivery_ids is not None else [d["delivery_id"] for d in self.get_deliveries(request_id, as_of)]
        if not dids:
            return []
        ph = ",".join("?" * len(dids))
        with self._connect_ro("secondary_reports.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ? ORDER BY delivery_id, reported_on, report_id",
                tuple(dids) + (as_of,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ad_limits(
        self,
        request_id: str,
        campaign_id: str,
        as_of: str,
        scope_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        sids = scope_ids if scope_ids is not None else {s["scope_id"] for s in self.get_scopes(request_id)}
        with self._connect_ro("ad_limits.sqlite") as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(ad_limits)").fetchall()}
            if "case_id" in cols:
                rows = conn.execute("SELECT * FROM ad_limits WHERE case_id = ? AND effective_on <= ?", (request_id, as_of)).fetchall()
                return [dict(r) for r in rows]
            if not sids:
                return []
            ph = ",".join("?" * len(sids))
            rows = conn.execute(
                f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND effective_on <= ?",
                tuple(sorted(sids)) + (as_of,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ab_tests(
        self,
        request_id: str,
        as_of: str,
        delivery_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        dids = delivery_ids if delivery_ids is not None else {d["delivery_id"] for d in self.get_deliveries(request_id, as_of)}
        with self._connect_ro("ab_tests.sqlite") as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(ab_tests)").fetchall()}
            if "case_id" in cols:
                rows = conn.execute("SELECT * FROM ab_tests WHERE case_id = ?", (request_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM ab_tests").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if "delivery_id" in d and dids and d["delivery_id"] not in dids and "case_id" not in cols:
                continue
            out.append(d)
        return out
