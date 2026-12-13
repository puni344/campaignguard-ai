"""Phase 6 tests: Unseen paraphrases, double negation, ambiguity flagging, and metamorphic invariants."""

from decimal import Decimal

from campaignguard.domain.requirements import extract_requirements
from campaignguard.domain.types import AnalysisRequest, Objective
from campaignguard.engines.metrics import evaluate_candidate
from campaignguard.engines.optimizer import solve_continuous_lp


def _make_req(q: str, rid: str = "r_gen") -> AnalysisRequest:
    return AnalysisRequest(
        request_id=rid,
        campaign_id="camp_gen",
        question=q,
        as_of="2026-07-01",
        decision_deadline="2026-07-05",
        budget_usd=Decimal("200"),
        objective=Objective.COST_PER_OUTCOME,
        success_event="order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10.0"),
    )


def test_unseen_paraphrase_and_scoped_double_negation():
    # Previously failed in Phase 0 probe!
    q1 = "Wait until Friday to deploy next week's budget, and split a follow-up check between two distinct banner variations."
    spec1 = extract_requirements(_make_req(q1))
    assert spec1.requires_proposed_followup is True

    # Scoped negation: headline test required, image test prohibited
    q2 = "Design a split-test for the headline, but do not propose any experiment on the image."
    spec2 = extract_requirements(_make_req(q2))
    assert spec2.requires_proposed_followup is True
    assert "headline" in spec2.followup_targets
    assert "image" in spec2.prohibited_followup_targets

    # Double negation preserves requirement
    q3 = "Do not omit a follow-up experiment on the video opener."
    spec3 = extract_requirements(_make_req(q3))
    assert spec3.requires_proposed_followup is True

    # Conflicting instructions flag ambiguity explicitly
    q4 = "Propose a headline experiment. Do not propose a headline test."
    spec4 = extract_requirements(_make_req(q4))
    assert spec4.ambiguity_flags


def test_metamorphic_invariance_under_reordering_renaming_and_noise():
    from campaignguard.domain.types import MeasurementStatus

    cands_a = [
        evaluate_candidate("ad_alpha", {"scope_id": "sc_north", "eligible": 1, "max_spend_usd": 120}, Decimal("100"), 25, MeasurementStatus.CONFIRMED, 2, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
        evaluate_candidate("ad_beta", {"scope_id": "sc_south", "eligible": 1, "max_spend_usd": 150}, Decimal("100"), 15, MeasurementStatus.CONFIRMED, 3, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
    ]
    res_a = solve_continuous_lp(Decimal("200"), cands_a, objective=Objective.COST_PER_OUTCOME)

    # Reorder rows & rename identifiers
    cands_b = [
        evaluate_candidate("var_B", {"scope_id": "market_2", "eligible": 1, "max_spend_usd": 150.00}, Decimal("100.00"), 15, MeasurementStatus.CONFIRMED, 3, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.00")),
        evaluate_candidate("var_A", {"scope_id": "market_1", "eligible": 1, "max_spend_usd": 120.00}, Decimal("100.00"), 25, MeasurementStatus.CONFIRMED, 2, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.00")),
    ]
    res_b = solve_continuous_lp(Decimal("200.00"), cands_b, objective=Objective.COST_PER_OUTCOME)

    assert res_a.objective_value == res_b.objective_value
    assert res_a.unallocated_budget_usd == res_b.unallocated_budget_usd
    assert sorted(x["allocation_usd"] for x in res_a.allocations) == sorted(x["allocation_usd"] for x in res_b.allocations)
