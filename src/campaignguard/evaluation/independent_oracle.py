"""Phase 8 + Phase 3 Hardened Genuinely Independent Evaluation Oracle.

DESIGN INVARIANT: This module NEVER imports `campaignguard.*` (`engines`,
`storage.report_authority`, `domain.requirements`, etc.).
All SQL reconstruction, delivery/outcome/secondary validation, constraint checks,
discrete enumeration, and rationale contradiction audits are implemented
independently from first principles.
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


def _d_norm_str(val: Any) -> str:
    d = _d(val)
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def _ind_rate_ok(nm: int, dn: int, op: str, lim: Decimal) -> bool:
    if dn <= 0:
        return False
    lhs, rhs = Decimal(nm) * Decimal("100"), lim * Decimal(dn)
    return lhs <= rhs if op == "<=" else lhs >= rhs


class IndependentReferenceOracle:
    """Separate SQL + independent mathematical & evidence reference evaluator."""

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
        """Independently check budget, delivery pairings, outcome/guardrail math, discrete optimality, feasibility & rationale."""
        req_id = str(request["case_id"])
        budget = _d(request["budget_usd"])
        lim = _d(request.get("secondary_limit_pct", 100))
        op = str(request.get("secondary_operator", "<="))
        obj_mode = str(request.get("objective", "cost_per_outcome"))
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
            findings.append("Negative or zero allocation or negative unallocated budget.")
        if abs((tot_alloc + unalloc) - budget) > Decimal("0.01"):
            checks["budget_conserved"] = False
            findings.append(f"Budget conservation broken: {tot_alloc} + {unalloc} != {budget}")

        # Independent SQLite snapshot verification: scopes, exact (ad_id, scope_id) deliveries, signed outcomes & secondary limits
        if db_snapshot is not None:
            scopes = db_snapshot.get("scopes", {})
            delivs = db_snapshot.get("deliveries") or []
            outs_raw = db_snapshot.get("outcomes") or []
            secs_raw = db_snapshot.get("secondary") or []

            deliv_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for d in delivs:
                deliv_by_pair.setdefault((str(d["ad_id"]), str(d["scope_id"])), []).append(d)

            def _ind_best_outcome(did: str) -> tuple[str, int | None]:
                cand_o = [o for o in outs_raw if str(o["delivery_id"]) == did]
                if not cand_o:
                    return ("unavailable", None)
                signed = [o for o in cand_o if "signed" in str(o.get("measurement_definition") or "").lower()]
                pool = signed if signed else cand_o
                best = max(pool, key=lambda x: (str(x.get("reported_on") or ""), str(x.get("report_id") or "")))
                return (str(best.get("stage") or "outcome").lower(), int(best["count"]) if best.get("count") is not None else None)

            for a in allocs:
                aid = str(a["ad_variant_id"])
                sid = str(a["scope"]["scope_id"])
                amt = _d(a["allocation_usd"])
                if sid not in scopes or int(scopes[sid].get("eligible", 0)) != 1:
                    checks["scope_eligible"] = False
                    findings.append(f"Funded scope {sid} missing or ineligible in independent DB check.")
                    continue
                if scopes[sid].get("max_spend_usd") is not None and amt > _d(scopes[sid]["max_spend_usd"]):
                    checks["scope_eligible"] = False
                    findings.append(f"Funded spend ${amt} exceeds scope {sid} cap.")

                if delivs and not discrete_options:
                    ds = deliv_by_pair.get((aid, sid))
                    if not ds:
                        checks["scope_eligible"] = False
                        findings.append(f"Funded pair ({aid}, {sid}) has zero valid deliveries in independent DB.")
                        continue
                    hist_sp = sum((_d(x["spend_usd"]) for x in ds), Decimal("0"))
                    hist_out = 0
                    missing_out = False
                    for d in ds:
                        st, cnt = _ind_best_outcome(str(d["delivery_id"]))
                        if st == "pending" or cnt is None:
                            missing_out = True
                        else:
                            hist_out += cnt
                    if missing_out or (obj_mode == "cost_per_outcome" and hist_out <= 0):
                        checks["scope_eligible"] = False
                        findings.append(f"Funded pair ({aid}, {sid}) has unresolved or zero outcomes (hist_out={hist_out}).")

                    # Independent secondary metric check (detects breached rates & missing denominators)
                    if secs_raw:
                        sn_tot = sd_tot = 0
                        sec_missing = False
                        for d in ds:
                            dsecs = [s for s in secs_raw if str(s["delivery_id"]) == str(d["delivery_id"])]
                            if not dsecs:
                                sec_missing = True
                                continue
                            bs = max(dsecs, key=lambda x: (str(x.get("reported_on") or ""), str(x.get("report_id") or "")))
                            bn, bd = int(bs.get("numerator") or 0), int(bs.get("denominator") or 0)
                            if bd <= 0:
                                sec_missing = True
                            sn_tot += bn
                            sd_tot += bd
                        grains = request.get("guardrail_grains") or ["ad_scope"]
                        if sec_missing or ("ad_scope" in grains and not _ind_rate_ok(sn_tot, sd_tot, op, lim)):
                            checks["scope_eligible"] = False
                            findings.append(f"Funded pair ({aid}, {sid}) fails independent secondary guardrail ({sn_tot}/{sd_tot}).")

                    # Check manipulated projected metrics on output allocation if supplied
                    if a.get("expected_outcomes") is not None and hist_sp > 0 and not missing_out:
                        exp_proj = (amt * Decimal(hist_out) / hist_sp).quantize(Decimal("0.01"))
                        if abs(_d(a["expected_outcomes"]) - exp_proj) > Decimal("0.5"):
                            checks["optimality_verified"] = False
                            findings.append(f"Manipulated expected_outcomes={a['expected_outcomes']} != DB projection {exp_proj} on ({aid}, {sid}).")
                    if a.get("projected_secondary_num") is not None and secs_raw:
                        if int(a["projected_secondary_num"]) != sn_tot or int(a.get("projected_secondary_den", sd_tot)) != sd_tot:
                            checks["optimality_verified"] = False
                            findings.append(f"Manipulated projected secondary metrics on ({aid}, {sid}).")

            # Continuous pooled account-wide guardrail verification across funded deliveries
            grains_cont = request.get("guardrail_grains") or ["ad_scope"]
            if allocs and not discrete_options and secs_raw and "account" in grains_cont:
                pool_num = Decimal("0")
                pool_den = Decimal("0")
                for a in allocs:
                    aid_p, sid_p = str(a["ad_variant_id"]), str(a["scope"]["scope_id"])
                    amt_p = _d(a["allocation_usd"])
                    ds_p = deliv_by_pair.get((aid_p, sid_p)) or []
                    hsp = sum((_d(x["spend_usd"]) for x in ds_p), Decimal("0"))
                    if hsp <= 0:
                        continue
                    sn_p = sd_p = 0
                    for d in ds_p:
                        dsecs = [s for s in secs_raw if str(s["delivery_id"]) == str(d["delivery_id"])]
                        if dsecs:
                            bs = max(dsecs, key=lambda x: (str(x.get("reported_on") or ""), str(x.get("report_id") or "")))
                            sn_p += int(bs.get("numerator") or 0)
                            sd_p += int(bs.get("denominator") or 0)
                    pool_num += amt_p * Decimal(sn_p) / hsp
                    pool_den += amt_p * Decimal(sd_p) / hsp
                if pool_den <= 0 or (op == "<=" and pool_num * Decimal("100") > lim * pool_den + Decimal("0.05")):
                    checks["scope_eligible"] = False
                    findings.append("Continuous allocation violates independent pooled account guardrail.")

        # Independent rationale consistency audit (decimal-safe splitting, empty-alloc checks, synonyms)
        funded_spends = {_d_norm_str(a["allocation_usd"]) for a in allocs}
        funded_ads = {str(a["ad_variant_id"]).lower() for a in allocs}
        ad_spends: dict[str, set[str]] = {}
        for a in allocs:
            ad_spends.setdefault(str(a["ad_variant_id"]).lower(), set()).add(_d_norm_str(a["allocation_usd"]))
        tot_norm = _d_norm_str(tot_alloc)
        bud_norm = _d_norm_str(budget)
        un_norm = _d_norm_str(unalloc)
        rl = rationale.lower()

        verb_re = re.compile(
            r"\b(?:do\s+not\s+|cannot\s+|never\s+|will\s+not\s+|not\s+)?(?:we\s+)?(?:book|fund|select|recommend|choose|run|approve|allocate|deploy)\s+(?:the\s+)?(.+)",
            re.IGNORECASE,
        )
        for sent in re.split(r"(?<=[!?])\s+|(?<!\d)\.(?!\d)\s*|\n+", rl):
            for cl_raw in re.split(r"[;]|,\s+(?=(?:we|allocate|book|fund|select|recommend|choose|deploy|do\s+not|cannot)\b)", sent):
                cl = cl_raw.strip()
                if not cl:
                    continue
                m = verb_re.search(cl)
                if not m:
                    continue
                if re.match(r"^(?:do\s+not|cannot|never|will\s+not|not)\b", m.group(0).lower()):
                    continue
                clause = m.group(1)
                for dm in re.finditer(r"\$(\d+(?:\.\d+)?)", clause):
                    amt_norm = _d_norm_str(dm.group(1))
                    post = clause[dm.end():dm.end() + 24]
                    if amt_norm == un_norm and any(w in post for w in ("unallocated", "remaining", "residual", "left")):
                        continue
                    is_bud_ref = amt_norm == bud_norm and any(w in post for w in ("budget", "available"))
                    slot_ok = False
                    if experiment_slots:
                        for sl in experiment_slots:
                            if sl.get("feasible") is True and _d_norm_str(sl["fee_usd"]) == amt_norm:
                                slot_ok = True
                    if is_bud_ref or slot_ok:
                        continue
                    if not allocs:
                        checks["rationale_consistent"] = False
                        findings.append(f"Rationale endorses spend ${dm.group(1)} when allocations_json is empty.")
                    elif amt_norm not in funded_spends and amt_norm != tot_norm:
                        checks["rationale_consistent"] = False
                        findings.append(f"Rationale endorses spend ${dm.group(1)} unsupported by selected allocations {sorted(funded_spends)}.")
                    elif amt_norm in funded_spends:
                        nxt = clause.find("$", dm.end())
                        seg_end = nxt if nxt != -1 else dm.end() + 45
                        near = [aid for aid in funded_ads if re.search(rf"\b{re.escape(aid)}\b", clause[dm.start():seg_end])]
                        for aid in near:
                            if amt_norm not in ad_spends.get(aid, set()) and amt_norm != tot_norm:
                                checks["rationale_consistent"] = False
                                findings.append(f"Rationale swaps spend ${amt_norm} onto {aid}.")

        # Independent infeasible / unknown experiment check (dl_ok NEVER defaults True when capacity/dates missing!)
        if experiment_slots:
            for sl in experiment_slots:
                fee = _d(sl["fee_usd"])
                rem_ok = fee <= unalloc
                enr_ok: bool | None = (
                    (int(sl["available_per_arm"]) >= int(sl["required_per_arm"]))
                    if (sl.get("required_per_arm") is not None and sl.get("available_per_arm") is not None)
                    else (True if sl.get("required_per_arm") is None else None)
                )
                if sl.get("deadline_iso") and sl.get("start_date_iso") and sl.get("daily_capacity_per_arm") and sl.get("required_per_arm"):
                    days = math.ceil(int(sl["required_per_arm"]) / int(sl["daily_capacity_per_arm"])) + int(sl.get("review_days", 0))
                    ro_date = date.fromisoformat(sl["start_date_iso"]) + timedelta(days=days)
                    dl_ok: bool | None = ro_date <= date.fromisoformat(sl["deadline_iso"])
                else:
                    dl_ok = None
                is_feas: bool | None = (True if (rem_ok is True and enr_ok is True and dl_ok is True) else (False if (rem_ok is False or enr_ok is False or dl_ok is False) else None))
                sname = str(sl["slot_name"]).lower()
                if is_feas is not True and re.search(rf"\b(?:recommend|use|select|run|choose|book|approve)\b[^.!?]{{0,50}}\b{re.escape(sname)}\b", rl):
                    if not re.search(rf"\b(?:not|cannot|infeasible|unknown)\b[^.!?]{{0,25}}\b{re.escape(sname)}\b", rl):
                        checks["experiment_feasible"] = False
                        findings.append(f"Rationale recommends infeasible/unknown experiment slot '{sl['slot_name']}' (feasible={is_feas}).")
            for cp in comps:
                if cp.get("status") == "proposed" and cp.get("fits_deadline") is True:
                    if not any(
                        sl.get("deadline_iso") and sl.get("start_date_iso") and sl.get("daily_capacity_per_arm") and sl.get("required_per_arm")
                        and (date.fromisoformat(sl["start_date_iso"]) + timedelta(days=math.ceil(int(sl["required_per_arm"]) / int(sl["daily_capacity_per_arm"])) + int(sl.get("review_days", 0)))) <= date.fromisoformat(sl["deadline_iso"])
                        for sl in experiment_slots
                    ):
                        checks["experiment_feasible"] = False
                        findings.append("Proposed comparison claims fits_deadline=True when no slot proves deadline feasibility.")

        # Independent discrete optimality & multi-grain guardrail verification
        if discrete_options and len(discrete_options) <= 14:
            incentive = _d(request.get("incentive_cost_usd", 0) or 0)
            grains = request.get("guardrail_grains") or ["account", "market"]

            best_score: Decimal | None = None
            for mask in range(1, 1 << len(discrete_options)):
                sub = [discrete_options[i] for i in range(len(discrete_options)) if (mask >> i) & 1]
                ids = {o["option_id"] for o in sub}
                if any(mx in ids for o in sub for mx in o.get("mutually_exclusive_with", [])):
                    continue
                sp = sum((_d(l["spend_usd"]) for o in sub for l in o["legs"]), Decimal("0"))
                if sp > budget:
                    continue
                if "account" in grains:
                    acc_nm = sum(int(l.get("sec_num", 0)) for o in sub for l in o["legs"])
                    acc_dn = sum(int(l.get("sec_den", 0)) for o in sub for l in o["legs"])
                    if not _ind_rate_ok(acc_nm, acc_dn, op, lim):
                        continue
                if "market" in grains:
                    by_mkt: dict[str, list[int]] = {}
                    for o in sub:
                        for l in o["legs"]:
                            m = l.get("region") or l["scope_id"]
                            by_mkt.setdefault(m, [0, 0])
                            by_mkt[m][0] += int(l.get("sec_num", 0))
                            by_mkt[m][1] += int(l.get("sec_den", 0))
                    if any(not _ind_rate_ok(nm, dn, op, lim) for nm, dn in by_mkt.values()):
                        continue
                if "ad_scope" in grains:
                    if any(not _ind_rate_ok(int(l.get("sec_num", 0)), int(l.get("sec_den", 0)), op, lim) for o in sub for l in o["legs"]):
                        continue

                tot_out = sum((_d(l["outcomes"]) for o in sub for l in o["legs"]), Decimal("0"))
                if obj_mode == "cost_per_outcome":
                    if tot_out <= 0:
                        continue
                    sc = -(sp / tot_out)
                elif obj_mode == "net_value":
                    sc = Decimal("0")
                    for o in sub:
                        for l in o["legs"]:
                            cpo_val = _d(l.get("contribution_per_outcome_usd", 0) or 0) - incentive
                            sc += _d(l["outcomes"]) * cpo_val - _d(l["spend_usd"])
                    if sc <= 0:
                        continue
                else:
                    sc = tot_out
                if best_score is None or sc > best_score:
                    best_score = sc

            selected_sub = []
            for o in discrete_options:
                if o["legs"] and all(
                    any(
                        a["ad_variant_id"] == lg["ad_id"]
                        and a["scope"]["scope_id"] == lg["scope_id"]
                        and _d(a["allocation_usd"]) == _d(lg["spend_usd"])
                        for a in allocs
                    )
                    for lg in o["legs"]
                ):
                    selected_sub.append(o)
            act_out = sum((_d(l["outcomes"]) for o in selected_sub for l in o["legs"]), Decimal("0"))
            act_sp = sum((_d(l["spend_usd"]) for o in selected_sub for l in o["legs"]), Decimal("0"))
            act_ok = bool(selected_sub)
            if act_ok and "account" in grains:
                act_ok = _ind_rate_ok(
                    sum(int(l.get("sec_num", 0)) for o in selected_sub for l in o["legs"]),
                    sum(int(l.get("sec_den", 0)) for o in selected_sub for l in o["legs"]),
                    op, lim,
                )
            if act_ok and "market" in grains:
                act_mkt: dict[str, list[int]] = {}
                for o in selected_sub:
                    for l in o["legs"]:
                        m = l.get("region") or l["scope_id"]
                        act_mkt.setdefault(m, [0, 0])
                        act_mkt[m][0] += int(l.get("sec_num", 0))
                        act_mkt[m][1] += int(l.get("sec_den", 0))
                act_ok = not any(not _ind_rate_ok(nm, dn, op, lim) for nm, dn in act_mkt.values())
            if not act_ok and allocs:
                checks["scope_eligible"] = False
                findings.append("Selected discrete plan violates independent pooled guardrail check.")
            if best_score is not None:
                if obj_mode == "cost_per_outcome":
                    act_sc = -(act_sp / act_out) if act_out > 0 else None
                elif obj_mode == "net_value":
                    act_sc = sum(
                        _d(l["outcomes"]) * (_d(l.get("contribution_per_outcome_usd", 0) or 0) - incentive) - _d(l["spend_usd"])
                        for o in selected_sub for l in o["legs"]
                    )
                else:
                    act_sc = act_out
                if act_sc is None or best_score > act_sc + Decimal("0.0001"):
                    checks["optimality_verified"] = False
                    findings.append(f"Suboptimal discrete selection for {obj_mode}: actual={act_sc} < reference optimum={best_score}.")

        # Check prohibited creatives (address or speech violations without waiver)
        creative_findings = output_record.get("creative_findings") or []
        req_prohibited_addr = request.get("prohibited_address_ads") or set()
        for cf in creative_findings:
            aid_c = str(cf.get("ad_id") or "").lower()
            sid_c = str(cf.get("scope_id") or "").lower()
            if aid_c in funded_ads and cf.get("address_state") == "DETECTED":
                if not req_prohibited_addr or aid_c in {x.lower() for x in req_prohibited_addr}:
                    # Respect placement matching if scope_id provided on finding
                    if not sid_c or any(str(a["ad_variant_id"]).lower() == aid_c and str(a["scope"]["scope_id"]).lower() == sid_c for a in allocs):
                        checks["scope_eligible"] = False
                        findings.append(f"Funded ad {aid_c} has detected prohibited creative address.")

        ref_ids = {str(r.get("source_id") or "") for r in refs}
        if not refs or not ref_ids:
            checks["citations_valid"] = False
            findings.append("Missing evidence_refs_json entries.")
        for aid in funded_ads:
            if aid not in {x.lower() for x in ref_ids}:
                checks["citations_valid"] = False
                findings.append(f"Funded ad {aid} not cited in evidence_refs_json.")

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
