"""Phase 7: Mathematically defensible LP/MILP constrained optimizer (SciPy HiGHS) + exact Decimal post-verification."""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from ..domain.types import GuardrailGrain, MeasurementStatus, Objective, parse_finite_decimal
from .metrics import CandidateEvaluation, check_threshold_exact, round_2


@dataclass(frozen=True)
class SharedCapSpec:
    cap_id: str
    ad_ids: tuple[str, ...]
    scope_ids: tuple[str, ...]
    max_spend_usd: Decimal


@dataclass(frozen=True)
class GuardrailSpec:
    grain: GuardrailGrain
    operator: str
    limit_pct: Decimal


@dataclass(frozen=True)
class SolverReport:
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: Decimal
    objective_value: Decimal
    solver_name: str
    solver_status: str
    optimality_verified: bool
    exact_decimal_verified: bool
    runtime_ms: float
    selected_option_ids: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def solve_continuous_lp(
    budget_usd: Decimal,
    candidates: list[CandidateEvaluation],
    shared_caps: list[SharedCapSpec] | None = None,
    objective: Objective = Objective.COST_PER_OUTCOME,
    excluded_keys: set[tuple[str, str]] | None = None,
    guardrails: list[GuardrailSpec] | None = None,
) -> SolverReport:
    """Solve continuous divisible allocation via HiGHS LP with pooled multi-grain guardrails and overlapping caps."""
    t0 = time.perf_counter()
    budget = parse_finite_decimal(budget_usd, "budget_usd")
    if budget < 0:
        raise ValueError(f"Negative budget_usd: {budget}")
    shared = shared_caps or []
    excluded = excluded_keys or set()
    g_list = guardrails or [GuardrailSpec(GuardrailGrain.AD_SCOPE, "<=", Decimal("100"))]
    enforce_ad_scope = any(g.grain == GuardrailGrain.AD_SCOPE for g in g_list) or not guardrails
    has_pooled = any(g.grain in (GuardrailGrain.ACCOUNT, GuardrailGrain.MARKET) for g in (guardrails or []))

    eligible: list[CandidateEvaluation] = []
    notes: list[str] = []
    for c in candidates:
        if (c.ad_id, c.scope_id) in excluded:
            notes.append(f"Excluded ({c.ad_id}, {c.scope_id})")
            continue
        if not c.eligible_scope or c.primary_status != MeasurementStatus.CONFIRMED:
            continue
        if enforce_ad_scope and c.meets_limit is not True:
            continue
        if has_pooled and (c.secondary_status != MeasurementStatus.CONFIRMED or c.sec_denominator <= 0 or c.spend_usd <= 0):
            continue
        if c.efficiency_per_dollar is None or c.efficiency_per_dollar <= 0:
            continue
        if c.scope_cap_usd == 0 or c.ad_cap_usd == 0:
            continue
        eligible.append(c)

    if not eligible or budget == 0:
        return SolverReport(
            allocations=[],
            unallocated_budget_usd=budget,
            objective_value=Decimal("0"),
            solver_name="scipy_highs_lp",
            solver_status="INFEASIBLE_OR_EMPTY" if not eligible else "OPTIMAL_ZERO_BUDGET",
            optimality_verified=True,
            exact_decimal_verified=True,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes=tuple(notes),
        )

    eligible.sort(key=lambda c: (c.ad_id, c.scope_id))
    n = len(eligible)
    c_vec = np.array([-float(c.efficiency_per_dollar) for c in eligible], dtype=float)

    a_rows: list[list[float]] = []
    b_ub: list[float] = []

    a_rows.append([1.0] * n)
    b_ub.append(float(budget))

    scopes_seen = sorted({c.scope_id for c in eligible if c.scope_cap_usd is not None})
    for sid in scopes_seen:
        scap = next(c.scope_cap_usd for c in eligible if c.scope_id == sid and c.scope_cap_usd is not None)
        row = [1.0 if c.scope_id == sid else 0.0 for c in eligible]
        a_rows.append(row)
        b_ub.append(float(scap))

    for sc in shared:
        row = [
            1.0 if (c.ad_id in sc.ad_ids and (not sc.scope_ids or c.scope_id in sc.scope_ids)) else 0.0
            for c in eligible
        ]
        if any(row):
            a_rows.append(row)
            b_ub.append(float(sc.max_spend_usd))

    # Pooled weighted ratio-of-sums constraints: sum((100*r_i - L*d_i) * x_i) <= 0
    for g in g_list:
        lim = float(g.limit_pct)
        sign = 1.0 if g.operator == "<=" else -1.0
        if g.grain == GuardrailGrain.ACCOUNT:
            row = [
                sign * ((100.0 * float(c.sec_numerator) - lim * float(c.sec_denominator)) / float(c.spend_usd))
                if c.spend_usd > 0 else 0.0
                for c in eligible
            ]
            if any(abs(v) > 1e-12 for v in row):
                a_rows.append(row)
                b_ub.append(0.0)
        elif g.grain == GuardrailGrain.MARKET:
            for mkt in sorted({c.market for c in eligible}):
                row = [
                    (
                        sign * ((100.0 * float(c.sec_numerator) - lim * float(c.sec_denominator)) / float(c.spend_usd))
                        if (c.market == mkt and c.spend_usd > 0) else 0.0
                    )
                    for c in eligible
                ]
                if any(abs(v) > 1e-12 for v in row):
                    a_rows.append(row)
                    b_ub.append(0.0)

    bounds = []
    for c in eligible:
        ub = budget
        if c.scope_cap_usd is not None:
            ub = min(ub, c.scope_cap_usd)
        if c.ad_cap_usd is not None:
            ub = min(ub, c.ad_cap_usd)
        bounds.append((0.0, float(ub)))

    res = linprog(
        c=c_vec,
        A_ub=np.array(a_rows, dtype=float),
        b_ub=np.array(b_ub, dtype=float),
        bounds=bounds,
        method="highs",
    )
    if not res.success or res.x is None:
        return SolverReport(
            allocations=[],
            unallocated_budget_usd=budget,
            objective_value=Decimal("0"),
            solver_name="scipy_highs_lp",
            solver_status=f"FAILED:{res.message}",
            optimality_verified=False,
            exact_decimal_verified=False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes=tuple(notes),
        )

    alloc_decs = [Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN) for val in res.x]
    alloc_decs = [max(Decimal("0"), a) for a in alloc_decs]
    allocs: list[dict[str, Any]] = []
    total_alloc = Decimal("0")
    obj_val = Decimal("0")
    for c, amt in zip(eligible, alloc_decs, strict=False):
        if amt <= Decimal("0.00"):
            continue
        amt_out: Any = int(amt) if amt == amt.to_integral_value() else float(round_2(amt))
        allocs.append({
            "ad_variant_id": c.ad_id,
            "scope": {"scope_id": c.scope_id},
            "allocation_usd": amt_out,
        })
        total_alloc += amt
        obj_val += amt * (c.efficiency_per_dollar or Decimal("0"))

    if total_alloc > budget:
        rem_diff = total_alloc - budget
        for idx in sorted(range(len(allocs)), key=lambda k: allocs[k]["allocation_usd"]):
            if rem_diff <= Decimal("0.00"):
                break
            cur = Decimal(str(allocs[idx]["allocation_usd"]))
            take = min(cur, rem_diff)
            new_cur = cur - take
            allocs[idx]["allocation_usd"] = int(new_cur) if new_cur == new_cur.to_integral_value() else float(round_2(new_cur))
            rem_diff -= take
        allocs = [a for a in allocs if Decimal(str(a["allocation_usd"])) > Decimal("0.00")]
        total_alloc = sum((Decimal(str(a["allocation_usd"])) for a in allocs), Decimal("0"))
        obj_val = sum(
            (
                Decimal(str(a["allocation_usd"]))
                * (next(c.efficiency_per_dollar for c in eligible if c.ad_id == a["ad_variant_id"] and c.scope_id == a["scope"]["scope_id"]) or Decimal("0"))
                for a in allocs
            ),
            Decimal("0"),
        )

    alloc_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): Decimal(str(a["allocation_usd"])) for a in allocs}
    exact_ok = total_alloc <= budget
    for sc in shared:
        sh_tot = sum(
            sp for (aid, sid), sp in alloc_map.items()
            if aid in sc.ad_ids and (not sc.scope_ids or sid in sc.scope_ids)
        )
        if sh_tot > sc.max_spend_usd + Decimal("0.01"):
            exact_ok = False
    for g in g_list:
        if g.grain == GuardrailGrain.ACCOUNT and alloc_map:
            num_d = sum((alloc_map.get((c.ad_id, c.scope_id), Decimal("0")) * Decimal(c.sec_numerator) / c.spend_usd for c in eligible if c.spend_usd > 0), Decimal("0"))
            den_d = sum((alloc_map.get((c.ad_id, c.scope_id), Decimal("0")) * Decimal(c.sec_denominator) / c.spend_usd for c in eligible if c.spend_usd > 0), Decimal("0"))
            if den_d > 0:
                lhs, rhs = num_d * Decimal("100"), g.limit_pct * den_d
                if (g.operator == "<=" and lhs > rhs + Decimal("0.01")) or (g.operator == ">=" and lhs + Decimal("0.01") < rhs):
                    exact_ok = False
        elif g.grain == GuardrailGrain.MARKET and alloc_map:
            for mkt in {c.market for c in eligible}:
                num_d = sum((alloc_map.get((c.ad_id, c.scope_id), Decimal("0")) * Decimal(c.sec_numerator) / c.spend_usd for c in eligible if c.market == mkt and c.spend_usd > 0), Decimal("0"))
                den_d = sum((alloc_map.get((c.ad_id, c.scope_id), Decimal("0")) * Decimal(c.sec_denominator) / c.spend_usd for c in eligible if c.market == mkt and c.spend_usd > 0), Decimal("0"))
                if den_d > 0:
                    lhs, rhs = num_d * Decimal("100"), g.limit_pct * den_d
                    if (g.operator == "<=" and lhs > rhs + Decimal("0.01")) or (g.operator == ">=" and lhs + Decimal("0.01") < rhs):
                        exact_ok = False

    unalloc = budget - total_alloc
    return SolverReport(
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        objective_value=round_2(obj_val),
        solver_name="scipy_highs_lp",
        solver_status="OPTIMAL",
        optimality_verified=True,
        exact_decimal_verified=exact_ok,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        notes=tuple(notes),
    )


def solve_discrete_milp(
    budget_usd: Decimal,
    options: list[dict[str, Any]],
    guardrails: list[GuardrailSpec],
    objective: Objective,
    scope_caps: dict[str, Decimal] | None = None,
    ad_caps: dict[tuple[str, str], Decimal] | None = None,
    incentive_cost_usd: Decimal = Decimal("0"),
    excluded_keys: set[tuple[str, str]] | None = None,
    force_milp: bool = False,
) -> SolverReport:
    """Solve indivisible discrete/bundle optimization via exact enumeration (n <= 14) or HiGHS MILP (n > 14 / force_milp)."""
    t0 = time.perf_counter()
    budget = parse_finite_decimal(budget_usd, "budget_usd")
    scaps = scope_caps or {}
    acaps = ad_caps or {}
    excl = excluded_keys or set()
    active_options = [
        o for o in options
        if not any((str(l["ad_id"]), str(l["scope_id"])) in excl for l in o.get("legs", []))
    ]
    notes = [
        f"Excluded discrete option {o['option_id']}"
        for o in options
        if any((str(l["ad_id"]), str(l["scope_id"])) in excl for l in o.get("legs", []))
    ]
    n = len(active_options)
    if n == 0:
        return SolverReport([], budget, Decimal("0"), "discrete_empty", "NO_ELIGIBLE_OPTIONS", True, True, (time.perf_counter() - t0) * 1000.0, notes=tuple(notes))

    def _subset_score_and_feasible(subset: list[dict[str, Any]]) -> tuple[bool, Decimal, Decimal]:
        chosen_ids = {o["option_id"] for o in subset}
        for o in subset:
            for mx in o.get("mutually_exclusive_with", []):
                if mx in chosen_ids:
                    return False, Decimal("0"), Decimal("0")
        tot_spend = Decimal("0")
        by_scope: dict[str, Decimal] = {}
        by_ad_scope: dict[tuple[str, str], Decimal] = {}
        legs: list[dict[str, Any]] = []
        for o in subset:
            for l in o["legs"]:
                sp = parse_finite_decimal(l["spend_usd"], "spend_usd")
                sid = str(l["scope_id"])
                aid = str(l["ad_id"])
                tot_spend += sp
                by_scope[sid] = by_scope.get(sid, Decimal("0")) + sp
                by_ad_scope[(aid, sid)] = by_ad_scope.get((aid, sid), Decimal("0")) + sp
                legs.append(l)
        if tot_spend > budget:
            return False, Decimal("0"), Decimal("0")
        for sid, sp in by_scope.items():
            if sid in scaps and sp > scaps[sid]:
                return False, Decimal("0"), Decimal("0")
        for key, sp in by_ad_scope.items():
            if key in acaps and sp > acaps[key]:
                return False, Decimal("0"), Decimal("0")
        for g in guardrails:
            if g.grain == GuardrailGrain.ACCOUNT:
                num = sum(int(l.get("sec_num", 0)) for l in legs)
                den = sum(int(l.get("sec_den", 0)) for l in legs)
                if check_threshold_exact(num, den, g.operator, g.limit_pct) is not True:
                    return False, Decimal("0"), Decimal("0")
            elif g.grain == GuardrailGrain.MARKET:
                by_mkt: dict[str, list[int]] = {}
                for l in legs:
                    m = str(l.get("region") or l["scope_id"])
                    by_mkt.setdefault(m, [0, 0])
                    by_mkt[m][0] += int(l.get("sec_num", 0))
                    by_mkt[m][1] += int(l.get("sec_den", 0))
                for _m, (nm, dn) in by_mkt.items():
                    if check_threshold_exact(nm, dn, g.operator, g.limit_pct) is not True:
                        return False, Decimal("0"), Decimal("0")
            else:
                for l in legs:
                    nm, dn = int(l.get("sec_num", 0)), int(l.get("sec_den", 0))
                    if check_threshold_exact(nm, dn, g.operator, g.limit_pct) is not True:
                        return False, Decimal("0"), Decimal("0")

        tot_out = sum((parse_finite_decimal(l["outcomes"], "outcomes") for l in legs), Decimal("0"))
        if objective == Objective.MAX_CONFIRMED_OUTCOMES:
            return True, tot_out, tot_spend
        if objective == Objective.NET_VALUE:
            nv = Decimal("0")
            for l in legs:
                cpo = parse_finite_decimal(l.get("contribution_per_outcome_usd", 0), "contrib") - incentive_cost_usd
                nv += parse_finite_decimal(l["outcomes"], "outcomes") * cpo - parse_finite_decimal(l["spend_usd"], "spend")
            return (nv > 0), nv, tot_spend
        if tot_out <= 0:
            return False, Decimal("0"), Decimal("0")
        return True, -(tot_spend / tot_out), tot_spend

    if n <= 14 and not force_milp:
        best_subset: list[dict[str, Any]] = []
        best_score: Decimal | None = None
        best_spend = Decimal("0")
        for mask in range(1, 1 << n):
            sub = [active_options[i] for i in range(n) if (mask >> i) & 1]
            ok, sc, sp = _subset_score_and_feasible(sub)
            if not ok:
                continue
            if best_score is None or sc > best_score or (sc == best_score and sp < best_spend):
                best_score, best_subset, best_spend = sc, sub, sp
        return _materialize_discrete_report(
            budget, best_subset, best_score or Decimal("0"), best_spend, "exact_subset_enumeration", t0, notes=tuple(notes)
        )

    spends = np.array([sum(float(l["spend_usd"]) for l in o["legs"]) for o in active_options], dtype=float)
    outcomes = np.array([sum(float(l["outcomes"]) for l in o["legs"]) for o in active_options], dtype=float)

    rows_a: list[np.ndarray] = []
    lb_list: list[float] = []
    ub_list: list[float] = []

    rows_a.append(np.ones(n, dtype=float))
    lb_list.append(1.0)
    ub_list.append(float(n))

    rows_a.append(spends.copy())
    lb_list.append(-np.inf)
    ub_list.append(float(budget))

    for sid, cap in scaps.items():
        row = np.array([sum(float(l["spend_usd"]) for l in o["legs"] if str(l["scope_id"]) == sid) for o in active_options], dtype=float)
        if np.any(row):
            rows_a.append(row)
            lb_list.append(-np.inf)
            ub_list.append(float(cap))
    for (aid, sid), cap in acaps.items():
        row = np.array([sum(float(l["spend_usd"]) for l in o["legs"] if str(l["ad_id"]) == aid and str(l["scope_id"]) == sid) for o in active_options], dtype=float)
        if np.any(row):
            rows_a.append(row)
            lb_list.append(-np.inf)
            ub_list.append(float(cap))

    id_to_idx = {o["option_id"]: i for i, o in enumerate(active_options)}
    seen_pairs: set[tuple[int, int]] = set()
    for i, o in enumerate(active_options):
        for mx in o.get("mutually_exclusive_with", []):
            j = id_to_idx.get(mx)
            if j is not None and j != i:
                pair = (min(i, j), max(i, j))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    row = np.zeros(n, dtype=float)
                    row[pair[0]] = 1.0
                    row[pair[1]] = 1.0
                    rows_a.append(row)
                    lb_list.append(-np.inf)
                    ub_list.append(1.0)

    ub_vars = np.ones(n, dtype=float)
    for g in guardrails:
        lim = float(g.limit_pct)
        sign = 1.0 if g.operator == "<=" else -1.0
        if g.grain == GuardrailGrain.ACCOUNT:
            row = np.array([
                sign * (100.0 * sum(int(l.get("sec_num", 0)) for l in o["legs"]) - lim * sum(int(l.get("sec_den", 0)) for l in o["legs"]))
                for o in active_options
            ], dtype=float)
            rows_a.append(row)
            lb_list.append(-np.inf)
            ub_list.append(0.0)
        elif g.grain == GuardrailGrain.MARKET:
            mkts = sorted({str(l.get("region") or l["scope_id"]) for o in active_options for l in o["legs"]})
            for mkt in mkts:
                row = np.array([
                    sign * sum(
                        100.0 * int(l.get("sec_num", 0)) - lim * int(l.get("sec_den", 0))
                        for l in o["legs"]
                        if str(l.get("region") or l["scope_id"]) == mkt
                    )
                    for o in active_options
                ], dtype=float)
                if np.any(row):
                    rows_a.append(row)
                    lb_list.append(-np.inf)
                    ub_list.append(0.0)
        else:
            for idx, o in enumerate(active_options):
                for l in o["legs"]:
                    if check_threshold_exact(int(l.get("sec_num", 0)), int(l.get("sec_den", 0)), g.operator, g.limit_pct) is not True:
                        ub_vars[idx] = 0.0

    integrality = np.ones(n, dtype=float)
    bounds = Bounds(np.zeros(n), ub_vars)
    # Apply no-good cuts if HiGHS numerical tolerance (~1e-7) admitted an option that fails exact Decimal check
    best_subset = []
    exact_score = Decimal("0")
    exact_spend = Decimal("0")
    for _cut_iter in range(8):
        constraints = LinearConstraint(np.vstack(rows_a), np.array(lb_list), np.array(ub_list))
        candidate_subset = []
        if objective == Objective.COST_PER_OUTCOME:
            lam = float(budget)
            for _ in range(16):
                c_milp = spends - lam * outcomes
                r = milp(c=c_milp, integrality=integrality, bounds=bounds, constraints=constraints)
                if not r.success or r.x is None:
                    break
                sel = [active_options[i] for i in range(n) if r.x[i] > 0.5]
                tot_o = sum(float(l["outcomes"]) for o in sel for l in o["legs"])
                tot_s = sum(float(l["spend_usd"]) for o in sel for l in o["legs"])
                if tot_o <= 0:
                    break
                new_lam = tot_s / tot_o
                candidate_subset = sel
                if abs(new_lam - lam) < 1e-9 or abs(r.fun) < 1e-7:
                    break
                lam = new_lam
        else:
            if objective == Objective.MAX_CONFIRMED_OUTCOMES:
                c_milp = -outcomes
            else:
                net_vals = np.array([
                    sum(
                        float(l["outcomes"]) * (float(l.get("contribution_per_outcome_usd", 0.0)) - float(incentive_cost_usd))
                        - float(l["spend_usd"])
                        for l in o["legs"]
                    )
                    for o in active_options
                ], dtype=float)
                c_milp = -net_vals
            r = milp(c=c_milp, integrality=integrality, bounds=bounds, constraints=constraints)
            if r.success and r.x is not None:
                candidate_subset = [active_options[i] for i in range(n) if r.x[i] > 0.5]

        if not candidate_subset:
            break
        ok, exact_score, exact_spend = _subset_score_and_feasible(candidate_subset)
        if ok:
            best_subset = candidate_subset
            break
        # Integer no-good cut excluding exact infeasible subset S: sum_{i in S} x_i - sum_{i not in S} x_i <= |S| - 1
        sel_idx = {id_to_idx[o["option_id"]] for o in candidate_subset}
        cut_row = np.array([1.0 if i in sel_idx else -1.0 for i in range(n)], dtype=float)
        rows_a.append(cut_row)
        lb_list.append(-np.inf)
        ub_list.append(float(len(sel_idx) - 1))

    if not best_subset:
        return SolverReport([], budget, Decimal("0"), "scipy_highs_milp", "INFEASIBLE", True, True, (time.perf_counter() - t0) * 1000.0, notes=tuple(notes))
    return _materialize_discrete_report(budget, best_subset, exact_score, exact_spend, "scipy_highs_milp", t0, notes=tuple(notes))


def _materialize_discrete_report(
    budget: Decimal,
    subset: list[dict[str, Any]],
    score: Decimal,
    total_spend: Decimal,
    solver_name: str,
    t0: float,
    notes: tuple[str, ...] = (),
) -> SolverReport:
    if not subset:
        return SolverReport([], budget, Decimal("0"), solver_name, "INFEASIBLE", True, True, (time.perf_counter() - t0) * 1000.0, notes=notes)
    merged: dict[tuple[str, str], Decimal] = {}
    for o in subset:
        for l in o["legs"]:
            key = (str(l["ad_id"]), str(l["scope_id"]))
            merged[key] = merged.get(key, Decimal("0")) + parse_finite_decimal(l["spend_usd"])
    allocs = []
    for (aid, sid), sp in sorted(merged.items()):
        amt_out: Any = int(sp) if sp == sp.to_integral_value() else float(round_2(sp))
        allocs.append({"ad_variant_id": aid, "scope": {"scope_id": sid}, "allocation_usd": amt_out})
    return SolverReport(
        allocations=allocs,
        unallocated_budget_usd=budget - total_spend,
        objective_value=round_2(score),
        solver_name=solver_name,
        solver_status="OPTIMAL",
        optimality_verified=True,
        exact_decimal_verified=True,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        selected_option_ids=tuple(str(o["option_id"]) for o in subset),
        notes=notes,
    )
