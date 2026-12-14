"""Parameterised, strictly read-only (?mode=ro) SQLite repository with case ownership guarantees."""

from __future__ import annotations

import contextlib
import csv
import json
import sqlite3
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..domain.types import AnalysisRequest, Objective, parse_finite_decimal
from .contracts import AuthoritativePackageLeg, AuthoritativePackageOption, AuthoritativeRestriction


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
                    f"SELECT * FROM ads WHERE ad_id IN ({ph}) AND campaign_id = ? AND ad_source = 'campaign'",
                    tuple(sorted(d_aids)) + (campaign_id,),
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

    def get_authoritative_discrete_packages(self, request_id: str) -> list[AuthoritativePackageOption]:
        """Load versioned, immutable discrete package options and legs directly from discrete_packages.sqlite."""
        db_file = self.data_dir / "discrete_packages.sqlite"
        if not db_file.exists():
            return []
        with self._connect_ro("discrete_packages.sqlite") as conn:
            opt_rows = conn.execute(
                "SELECT * FROM package_options WHERE case_id = ? ORDER BY contract_version DESC, option_id",
                (request_id,),
            ).fetchall()
            if not opt_rows:
                return []
            latest_ver = max(int(r["contract_version"]) for r in opt_rows)
            opts_cur = [r for r in opt_rows if int(r["contract_version"]) == latest_ver]
            options: list[AuthoritativePackageOption] = []
            for r in opts_cur:
                oid = str(r["option_id"])
                leg_rows = conn.execute(
                    "SELECT * FROM package_legs WHERE option_id = ? AND contract_version = ? ORDER BY leg_idx",
                    (oid, latest_ver),
                ).fetchall()
                legs = tuple(
                    AuthoritativePackageLeg(
                        ad_id=str(lr["ad_id"]),
                        scope_id=str(lr["scope_id"]),
                        region=str(lr["market"]),
                        spend_usd=parse_finite_decimal(lr["spend_usd"], "spend_usd"),
                        outcomes=parse_finite_decimal(lr["outcomes"], "outcomes"),
                        contribution_per_outcome_usd=Decimal(str(lr["contribution_per_outcome_usd"] or 0)),
                        sec_num=int(lr["sec_num"]),
                        sec_den=int(lr["sec_den"]),
                    )
                    for lr in leg_rows
                )
                mx = tuple(json.loads(r["mutually_exclusive_with_json"] or "[]"))
                options.append(
                    AuthoritativePackageOption(
                        option_id=oid,
                        case_id=request_id,
                        contract_version=latest_ver,
                        mutually_exclusive_with=mx,
                        legs=legs,
                    )
                )
            return options

    def get_authoritative_experiment_slots(self, request_id: str) -> list[dict[str, Any]]:
        """Load immutable experiment contract slots directly from experiment_contracts.sqlite."""
        db_file = self.data_dir / "experiment_contracts.sqlite"
        if not db_file.exists():
            return []
        with self._connect_ro("experiment_contracts.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_slots WHERE case_id = ? ORDER BY contract_version DESC, slot_name",
                (request_id,),
            ).fetchall()
        if not rows:
            return []
        latest_ver = max(int(r["contract_version"]) for r in rows)
        out: list[dict[str, Any]] = []
        for r in rows:
            if int(r["contract_version"]) != latest_ver:
                continue
            out.append({
                "slot_name": str(r["slot_name"]),
                "contract_version": latest_ver,
                "arm_media_costs_usd": [str(parse_finite_decimal(x, "arm_media_cost")) for x in json.loads(r["arm_media_costs_json"])],
                "one_time_setup_fee_usd": str(parse_finite_decimal(r["one_time_setup_fee_usd"], "one_time_setup_fee_usd")),
                "required_per_arm": r["required_per_arm"],
                "available_per_arm": r["available_per_arm"],
                "daily_capacity_per_arm": r["daily_capacity_per_arm"],
                "review_days": r["review_days"],
                "start_date_iso": r["start_date_iso"],
                "deadline_iso": r["deadline_iso"],
            })
        return out

    def get_creative_restrictions(self, request_id: str, as_of: str) -> list[AuthoritativeRestriction]:
        """Load active, unsuperseded placement-specific creative restrictions effective <= as_of."""
        db_file = self.data_dir / "creative_restrictions.sqlite"
        if not db_file.exists():
            return []
        with self._connect_ro("creative_restrictions.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM creative_restrictions WHERE case_id = ? AND effective_on <= ? AND reported_on <= ? ORDER BY restriction_id",
                (request_id, as_of, as_of),
            ).fetchall()
        all_r = [
            AuthoritativeRestriction(
                restriction_id=str(r["restriction_id"]),
                case_id=str(r["case_id"]),
                ad_id=str(r["ad_id"]),
                scope_id=str(r["scope_id"]) if r["scope_id"] else None,
                restriction_type=str(r["restriction_type"]),
                rule_mode=str(r["rule_mode"]),
                pattern_value=str(r["pattern_value"]) if r["pattern_value"] else None,
                window_start_ms=int(r["window_start_ms"]) if r["window_start_ms"] is not None else None,
                window_end_ms=int(r["window_end_ms"]) if r["window_end_ms"] is not None else None,
                crop_top_pct=float(r["crop_top_pct"]) if r["crop_top_pct"] is not None else None,
                effective_on=str(r["effective_on"]),
                reported_on=str(r["reported_on"]),
                superseded_by=str(r["superseded_by"]) if r["superseded_by"] else None,
            )
            for r in rows
        ]
        active_rids = {x.restriction_id for x in all_r}
        return [x for x in all_r if not (x.superseded_by and x.superseded_by in active_rids)]
