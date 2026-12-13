"""Phase 7 tests: HiGHS LP/MILP overlapping shared caps, N > 18 scaling, and Hypothesis property tests."""

from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from campaignguard.domain.types import GuardrailGrain, MeasurementStatus, Objective
from campaignguard.engines.metrics import evaluate_candidate
from campaignguard.engines.optimizer import (
    GuardrailSpec,
    SharedCapSpec,
    solve_continuous_lp,
    solve_discrete_milp,
)


def test_lp_solves_overlapping_shared_caps_optimally_beating_greedy():
    # Greedy picks ad_1 ($50 -> 50 outcomes, starving ad_2 + ad_3).
    # HiGHS LP allocates ad_2=$50 + ad_3=$50 -> 80 outcomes (+60% optimal)!
    cands = [
        evaluate_candidate("ad_1", {"scope_id": "s1", "eligible": 1, "max_spend_usd": 50}, Decimal("100"), 100, MeasurementStatus.CONFIRMED, 1, 100, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
        evaluate_candidate("ad_2", {"scope_id": "s2", "eligible": 1, "max_spend_usd": 50}, Decimal("125"), 100, MeasurementStatus.CONFIRMED, 1, 100, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
        evaluate_candidate("ad_3", {"scope_id": "s3", "eligible": 1, "max_spend_usd": 50}, Decimal("125"), 100, MeasurementStatus.CONFIRMED, 1, 100, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
    ]
    scaps = [
        SharedCapSpec("sc_1", ("ad_1", "ad_2"), ("s1", "s2"), Decimal("50")),
        SharedCapSpec("sc_2", ("ad_1", "ad_3"), ("s1", "s3"), Decimal("50")),
    ]
    rep = solve_continuous_lp(Decimal("100"), cands, shared_caps=scaps)
    assert rep.solver_status == "OPTIMAL"
    assert rep.objective_value == Decimal("80.00")
    by_ad = {a["ad_variant_id"]: a["allocation_usd"] for a in rep.allocations}
    assert by_ad == {"ad_2": 50, "ad_3": 50}


def test_discrete_milp_scales_beyond_18_options_without_crashing():
    options = [
        {
            "option_id": f"opt_{i:02d}",
            "legs": [{
                "ad_id": f"ad_{i:02d}",
                "scope_id": f"sc_{i % 3}",
                "region": f"Region_{i % 3}",
                "spend_usd": 10 + (i % 5),
                "outcomes": 4 + (i % 7),
                "sec_num": 1 if i % 4 == 0 else 0,
                "sec_den": 20,
            }],
        }
        for i in range(25)
    ]
    rep = solve_discrete_milp(
        Decimal("100"),
        options,
        [GuardrailSpec(GuardrailGrain.ACCOUNT, "<=", Decimal("10.0"))],
        Objective.MAX_CONFIRMED_OUTCOMES,
    )
    assert rep.solver_name == "scipy_highs_milp"
    assert rep.solver_status == "OPTIMAL"
    assert rep.exact_decimal_verified
    assert rep.unallocated_budget_usd >= Decimal("0")
    assert rep.runtime_ms < 2000.0


@settings(max_examples=40, deadline=None)
@given(
    b=st.integers(min_value=20, max_value=500),
    c1=st.integers(min_value=10, max_value=200),
    c2=st.integers(min_value=10, max_value=200),
    o1=st.integers(min_value=5, max_value=80),
    o2=st.integers(min_value=5, max_value=80),
    sh=st.integers(min_value=10, max_value=250),
)
def test_property_lp_conserves_budget_and_shared_caps(b, c1, c2, o1, o2, sh):
    cands = [
        evaluate_candidate("a1", {"scope_id": "s1", "eligible": 1, "max_spend_usd": c1}, Decimal("100"), o1, MeasurementStatus.CONFIRMED, 1, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10")),
        evaluate_candidate("a2", {"scope_id": "s2", "eligible": 1, "max_spend_usd": c2}, Decimal("100"), o2, MeasurementStatus.CONFIRMED, 1, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10")),
    ]
    sc = [SharedCapSpec("shared", ("a1", "a2"), ("s1", "s2"), Decimal(sh))]
    rep = solve_continuous_lp(Decimal(b), cands, shared_caps=sc)
    tot = sum((Decimal(str(a["allocation_usd"])) for a in rep.allocations), Decimal("0"))
    assert tot + rep.unallocated_budget_usd == Decimal(b)
    assert tot <= Decimal(sh) + Decimal("0.02")
