"""Phase 8: Genuinely independent evaluation oracle.

DESIGN INVARIANT: This module NEVER imports `campaignguard.engines.*`,
`campaignguard.storage.report_authority`, or `campaignguard.domain.requirements`.
All SQL reconstruction, constraint checks, discrete enumeration, and rationale
contradiction audits are implemented independently from first principles.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any


@dataclass
class IndependentAuditResult:
    request_id: str
    passed: bool
    verdict: str  # "PASS_INDEPENDENT" | "FAIL_FINANCIAL" | "FAIL_EXCLUSION" | "FAIL_RATIONALE" | "FAIL_FEASIBILITY" | "FAIL_ENTAILMENT"
    checks: dict[str, bool] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)


def _d(val: Any) -> Decimal:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Invalid scalar: {val!r}")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"Non-finite float: {val!r}")
    out = Decimal(str(val).strip())
    if not out.is_finite():
        raise ValueError(f"Non-finite Decimal: {val!r}")
    return out


class IndependentReferenceOracle:
    """Separate SQL + independent mathematical reference evaluator."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir).resolve()

    @contextlib.contextmanager
    def _ro_conn(self, db_name: str):
        p = (self.data_dir / db_name).resolve()
        conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def reconstruct_case_evidence(self, request_id: str, as_of: str) -> dict[str, Any]:
        with self._ro_conn("case_scopes.sqlite") as sc:
            scopes = {r["scope_id"]: dict(r) for r in sc.execute("SELECT * FROM case_scopes WHERE case_id = ?", (request_id,)).fetchall()}
        sids = sorted(scopes.keys())
        deliveries = []
        if sids:
            ph = ",".join("?" * len(sids))
            with self._ro_conn("delivery_report.sqlite") as dc:
                deliveries = [
                    dict(r) for r in dc.execute(
                        f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                        tuple(sids) + (as_of,),
                    ).fetchall()
                ]
        dids = [d["delivery_id"] for d in deliveries]
        outcomes, secs = [], []
        if dids:
            ph = ",".join("?" * len(dids))
            with self._ro_conn("outcome_reports.sqlite") as oc:
                outcomes = [
                    dict(r) for r in oc.execute(
                        f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                        tuple(dids) + (as_of,),
                    ).fetchall()
                ]
            with self._ro_conn("secondary_reports.sqlite") as src:
                secs = [
                    dict(r) for r in src.execute(
                        f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                        tuple(dids) + (as_of,),
                    ).fetchall()
                ]
        return {"scopes": scopes, "deliveries": deliveries, "outcomes": outcomes, "secondary": secs}

    def audit_decision_output(
        self,
        request: dict[str, Any],
        output_record: dict[str, Any],
        db_snapshot: dict[str, Any] | None = None,
        discrete_options: list[dict[str, Any]] | None = None,
        experiment_slots: list[dict[str, Any]] | None = None,
    ) -> IndependentAuditResult:
        """Independently check budget conservation, eligibility, exclusions, discrete optimality, feasibility, entailment & rationale."""
        req_id = str(request["case_id"])
        budget = _d(request["budget_usd"])
        checks = {
            "budget_conserved": True,
            "scope_eligible": True,
            "citations_valid": True,
            "rationale_consistent": True,
            "experiment_feasible": True,
            "optimality_verified": True,
        }
        findings: list[str] = []

        try:
            allocs = json.loads(output_record["allocations_json"]) if isinstance(output_record["allocations_json"], str) else output_record["allocations_json"]
            unalloc = _d(output_record["unallocated_budget_usd"])
            comps = json.loads(output_record["comparisons_json"]) if isinstance(output_record["comparisons_json"], str) else output_record["comparisons_json"]
            refs = json.loads(output_record["evidence_refs_json"]) if isinstance(output_record["evidence_refs_json"], str) else output_record["evidence_refs_json"]
            rationale = str(output_record.get("rationale") or "")
        except Exception as exc:
            return IndependentAuditResult(req_id, False, "FAIL_FINANCIAL", {**checks, "budget_conserved": False}, [f"Invalid record JSON/numeric: {exc}"])

        tot_alloc = sum((_d(a["allocation_usd"]) for a in allocs), Decimal("0"))
        if any(_d(a["allocation_usd"]) <= 0 for a in allocs) or unalloc < 0:
            checks["budget_conserved"] = False
            findings.append("Negative allocation or unallocated budget.")
        if abs((tot_alloc + unalloc) - budget) > Decimal("0.01"):
            checks["budget_conserved"] = False
            findings.append(f"Budget conservation broken: {tot_alloc} + {unalloc} != {budget}")

        # Check scope eligibility independently via SQLite snapshot if provided
        if db_snapshot is not None:
            scopes = db_snapshot.get("scopes", {})
            for a in allocs:
                sid = a["scope"]["scope_id"]
                if sid not in scopes or int(scopes[sid].get("eligible", 0)) != 1:
                    checks["scope_eligible"] = False
                    findings.append(f"Funded scope {sid} missing or ineligible in independent DB check.")
                elif scopes[sid].get("max_spend_usd") is not None and _d(a["allocation_usd"]) > _d(scopes[sid]["max_spend_usd"]):
                    checks["scope_eligible"] = False
                    findings.append(f"Funded spend ${a['allocation_usd']} exceeds scope {sid} cap.")

        # Independent rationale consistency audit (catches case_442 & case_459)
        funded_spends = {str(_d(a["allocation_usd"]).normalize()) for a in allocs}
        funded_ads = {str(a["ad_variant_id"]).lower() for a in allocs}
        rl = rationale.lower()

        for m in re.finditer(r"\b(?:we\s+)?(?:book|fund|select|recommend|choose)\s+([^.!?]{3,90})", rl):
            pre = rl[max(0, m.start() - 18):m.start()]
            if any(neg in pre for neg in ("not ", "never ", "cannot ", "reject", "do not ")):
                continue
            clause = m.group(1)
            for dm in re.finditer(r"\$(\d+(?:\.\d+)?)", clause):
                amt_norm = str(_d(dm.group(1)).normalize())
                tot_norm = str(tot_alloc.normalize())
                bud_norm = str(budget.normalize())
                un_norm = str(unalloc.normalize())
                post = clause[dm.end():dm.end() + 20]
                if amt_norm == un_norm and any(w in post for w in ("unallocated", "remaining", "residual", "left")):
                    continue
                is_bud_ref = amt_norm == bud_norm and any(w in post for w in ("budget", "available"))
                if allocs and amt_norm not in funded_spends and amt_norm != tot_norm and not is_bud_ref:
                    # Check if matching a genuinely feasible experiment slot cost
                    slot_ok = False
                    if experiment_slots:
                        for sl in experiment_slots:
                            if sl.get("feasible") is True and str(_d(sl["fee_usd"]).normalize()) == amt_norm:
                                slot_ok = True
                    if not slot_ok:
                        checks["rationale_consistent"] = False
                        findings.append(f"Rationale endorses spend ${dm.group(1)} unsupported by selected allocations {sorted(funded_spends)}.")

        # Independent infeasible-experiment check (catches case_459!)
        if experiment_slots:
            for sl in experiment_slots:
                fee = _d(sl["fee_usd"])
                rem_ok = fee <= unalloc
                enr_ok = True
                if sl.get("required_per_arm") is not None:
                    enr_ok = sl.get("available_per_arm") is not None and int(sl["available_per_arm"]) >= int(sl["required_per_arm"])
                dl_ok = True
                if sl.get("deadline_iso") and sl.get("start_date_iso") and sl.get("daily_capacity_per_arm") and sl.get("required_per_arm"):
                    days = math.ceil(int(sl["required_per_arm"]) / int(sl["daily_capacity_per_arm"])) + int(sl.get("review_days", 0))
                    ro_date = date.fromisoformat(sl["start_date_iso"]) + timedelta(days=days)
                    dl_ok = ro_date <= date.fromisoformat(sl["deadline_iso"])
                is_feas = rem_ok and enr_ok and dl_ok
                sname = str(sl["slot_name"]).lower()
                if not is_feas and re.search(rf"\b(?:recommend|use|select|run|choose)\b[^.!?]{{0,50}}\b{re.escape(sname)}\b", rl):
                    if not re.search(rf"\b(?:not|cannot|infeasible)\b[^.!?]{{0,25}}\b{re.escape(sname)}\b", rl):
                        checks["experiment_feasible"] = False
                        findings.append(f"Rationale recommends infeasible experiment slot '{sl['slot_name']}'.")
            for cp in comps:
                if cp.get("status") == "proposed" and cp.get("fits_deadline") is True:
                    # Ensure at least one slot actually fits deadline!
                    if not any(
                        sl.get("deadline_iso") and sl.get("start_date_iso")
                        and (date.fromisoformat(sl["start_date_iso"]) + timedelta(days=math.ceil(int(sl["required_per_arm"]) / int(sl["daily_capacity_per_arm"])) + int(sl.get("review_days", 0)))) <= date.fromisoformat(sl["deadline_iso"])
                        for sl in experiment_slots if sl.get("daily_capacity_per_arm") and sl.get("required_per_arm")
                    ):
                        checks["experiment_feasible"] = False
                        findings.append("Proposed comparison claims fits_deadline=True when no slot meets deadline.")

        # Independent brute-force optimality verification for tiny discrete benchmarks (N <= 10)
        if discrete_options and len(discrete_options) <= 10:
            lim = _d(request["secondary_limit_pct"])
            best_out = Decimal("-1")
            for mask in range(1, 1 << len(discrete_options)):
                sub = [discrete_options[i] for i in range(len(discrete_options)) if (mask >> i) & 1]
                ids = {o["option_id"] for o in sub}
                if any(mx in ids for o in sub for mx in o.get("mutually_exclusive_with", [])):
                    continue
                sp = sum((_d(l["spend_usd"]) for o in sub for l in o["legs"]), Decimal("0"))
                if sp > budget:
                    continue
                # Check per-market & account rate independently
                by_mkt: dict[str, list[int]] = {}
                for o in sub:
                    for l in o["legs"]:
                        m = l.get("region") or l["scope_id"]
                        by_mkt.setdefault(m, [0, 0])
                        by_mkt[m][0] += int(l.get("sec_num", 0))
                        by_mkt[m][1] += int(l.get("sec_den", 0))
                if any(dn == 0 or Decimal(nm) * Decimal("100") > lim * Decimal(dn) for nm, dn in by_mkt.values()):
                    continue
                outs = sum((_d(l["outcomes"]) for o in sub for l in o["legs"]), Decimal("0"))
                if outs > best_out:
                    best_out = outs
            # Compute actual funded outcomes
            actual_out = Decimal("0")
            # Match funded spend map cleanly
            for o in discrete_options:
                if len(o["legs"]) == 1:
                    l0 = o["legs"][0]
                    if any(a["ad_variant_id"] == l0["ad_id"] and a["scope"]["scope_id"] == l0["scope_id"] and _d(a["allocation_usd"]) == _d(l0["spend_usd"]) for a in allocs):
                        actual_out += _d(l0["outcomes"])
                elif len(o["legs"]) == 2:
                    if all(any(a["ad_variant_id"] == lg["ad_id"] and a["scope"]["scope_id"] == lg["scope_id"] and _d(a["allocation_usd"]) == _d(lg["spend_usd"]) for a in allocs) for lg in o["legs"]):
                        actual_out += sum((_d(lg["outcomes"]) for lg in o["legs"]), Decimal("0"))
            if best_out > actual_out:
                checks["optimality_verified"] = False
                findings.append(f"Suboptimal discrete selection: actual outcomes={actual_out} < reference optimum={best_out}.")

        # Citations non-empty & funded ads covered
        ref_ids = {str(r.get("source_id") or "") for r in refs}
        if not refs or not ref_ids:
            checks["citations_valid"] = False
            findings.append("Missing evidence_refs_json entries.")
        for aid in funded_ads:
            if aid not in {x.lower() for x in ref_ids}:
                checks["citations_valid"] = False
                findings.append(f"Funded ad {aid} not cited in evidence_refs_json.")

        # Determine priority failure bucket
        verdict = "PASS_INDEPENDENT"
        if not checks["budget_conserved"] or not checks["scope_eligible"] or not checks["optimality_verified"]:
            verdict = "FAIL_FINANCIAL"
        elif not checks["experiment_feasible"]:
            verdict = "FAIL_FEASIBILITY"
        elif not checks["rationale_consistent"]:
            verdict = "FAIL_RATIONALE"
        elif not checks["citations_valid"]:
            verdict = "FAIL_ENTAILMENT"

        return IndependentAuditResult(req_id, verdict == "PASS_INDEPENDENT", verdict, checks, findings)
