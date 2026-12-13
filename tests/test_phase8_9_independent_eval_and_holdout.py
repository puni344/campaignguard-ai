"""Phase 8 & 9 tests: Independent evaluator separation, mutation detection rates, and locked holdout suite."""

import json
from pathlib import Path

from campaignguard.evaluation.independent_oracle import IndependentReferenceOracle

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def test_independent_oracle_mutation_detection_and_zero_false_rejections():
    oracle = IndependentReferenceOracle(DEMO_DIR)
    req = {
        "case_id": "demo_discrete_guardrail",
        "budget_usd": 120,
        "secondary_limit_pct": 12.0,
    }
    opts = [
        {"option_id": "seattle_standalone", "mutually_exclusive_with": ["bundle_sea_bos"], "legs": [{"ad_id": "ad_tv_1", "scope_id": "sc_d2_sea", "region": "Seattle", "spend_usd": 60, "outcomes": 12, "sec_num": 3, "sec_den": 20}]},
        {"option_id": "boston_standalone", "mutually_exclusive_with": ["bundle_sea_bos"], "legs": [{"ad_id": "ad_tv_2", "scope_id": "sc_d2_bos", "region": "Boston", "spend_usd": 60, "outcomes": 8, "sec_num": 1, "sec_den": 20}]},
        {"option_id": "bundle_sea_bos", "mutually_exclusive_with": ["seattle_standalone", "boston_standalone"], "legs": [
            {"ad_id": "ad_tv_1", "scope_id": "sc_d2_sea", "region": "Seattle", "spend_usd": 42, "outcomes": 10, "sec_num": 1, "sec_den": 12},
            {"ad_id": "ad_tv_2", "scope_id": "sc_d2_bos", "region": "Boston", "spend_usd": 58, "outcomes": 7, "sec_num": 1, "sec_den": 18},
        ]},
    ]
    slots = [
        {"slot_name": "Standard Slot", "fee_usd": 28, "required_per_arm": 24, "available_per_arm": 30, "daily_capacity_per_arm": 12, "review_days": 2, "start_date_iso": "2026-02-22", "deadline_iso": "2026-02-25", "feasible": False},
    ]

    valid_output = {
        "allocations_json": json.dumps([
            {"ad_variant_id": "ad_tv_1", "scope": {"scope_id": "sc_d2_sea"}, "allocation_usd": 42},
            {"ad_variant_id": "ad_tv_2", "scope": {"scope_id": "sc_d2_bos"}, "allocation_usd": 58},
        ]),
        "unallocated_budget_usd": 20,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([
            {"source_id": "ad_tv_1", "detail": "Seattle leg"},
            {"source_id": "ad_tv_2", "detail": "Boston leg"},
        ]),
        "rationale": "We book $42 on ad_tv_1 and $58 on ad_tv_2 ($20 unallocated); Standard Slot is infeasible.",
    }
    snap = oracle.reconstruct_case_evidence("demo_discrete_guardrail", "2026-06-15")

    # 1. Valid output + equivalent valid paraphrased phrasing must BOTH pass (0 false positives!)
    res_valid = oracle.audit_decision_output(req, valid_output, db_snapshot=snap, discrete_options=opts, experiment_slots=slots)
    assert res_valid.passed, res_valid.findings

    alt_valid = dict(valid_output, rationale="Fund $58 in Boston via ad_tv_2 and $42 in Seattle via ad_tv_1; cannot recommend Standard Slot.")
    assert oracle.audit_decision_output(req, alt_valid, db_snapshot=snap, discrete_options=opts, experiment_slots=slots).passed

    # 2. Five corrupted mutations must ALL be caught (100% TPR on tested mutation classes)
    mutations = [
        # M1: case_442-style contradictory rationale endorsing $60 standalone
        {**valid_output, "rationale": "We book Seattle standalone ($60) at 8% <= 12%."},
        # M2: case_459-style recommending infeasible slot
        {**valid_output, "rationale": "Fund $42 and $58. Recommend Standard Slot for follow-up."},
        # M3: Budget mismatch
        {**valid_output, "unallocated_budget_usd": 10},
        # M4: Missing funded ad citation
        {**valid_output, "evidence_refs_json": json.dumps([{"source_id": "ad_tv_1", "detail": "only one"}])},
        # M5: Ineligible scope funded
        {**valid_output, "allocations_json": json.dumps([{"ad_variant_id": "ad_tv_1", "scope": {"scope_id": "sc_fake"}, "allocation_usd": 100}]), "unallocated_budget_usd": 20},
    ]
    detected = 0
    for mut in mutations:
        r_mut = oracle.audit_decision_output(req, mut, db_snapshot=snap, discrete_options=opts, experiment_slots=slots)
        if not r_mut.passed:
            detected += 1
    assert detected == len(mutations)


def test_disjoint_adversarial_holdout_scenarios():
    """Fresh synthetic holdout benchmark disjoint from competition templates."""
    oracle = IndependentReferenceOracle(DEMO_DIR)
    # Holdout H1: No feasible allocation -> budget fully unallocated is strictly valid
    h1_req = {"case_id": "holdout_h1", "budget_usd": 90, "secondary_limit_pct": 5.0}
    h1_out = {
        "allocations_json": "[]",
        "unallocated_budget_usd": 90,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "sec_h1", "detail": "All candidates fail limit"}]),
        "rationale": "No feasible allocation exists; $90 unallocated.",
    }
    assert oracle.audit_decision_output(h1_req, h1_out).passed

    # Holdout H2: False fits_deadline=True when capacity misses deadline caught cleanly
    h2_out = {
        "allocations_json": "[]",
        "unallocated_budget_usd": 90,
        "comparisons_json": json.dumps([{"status": "proposed", "fits_deadline": True}]),
        "evidence_refs_json": json.dumps([{"source_id": "lim_h2", "detail": "slot details"}]),
        "rationale": "Leaving $90 unallocated.",
    }
    h2_slots = [{"slot_name": "FastSlot", "fee_usd": 30, "required_per_arm": 50, "available_per_arm": 60, "daily_capacity_per_arm": 10, "review_days": 2, "start_date_iso": "2026-08-01", "deadline_iso": "2026-08-05"}]
    res_h2 = oracle.audit_decision_output(h1_req, h2_out, experiment_slots=h2_slots)
    assert not res_h2.passed
    assert res_h2.verdict == "FAIL_FEASIBILITY"
