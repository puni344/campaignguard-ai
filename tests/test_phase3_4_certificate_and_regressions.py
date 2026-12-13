"""Phase 3 & 4 tests: DecisionCertificate rationale grounding & benchmark regression families."""

from decimal import Decimal
from pathlib import Path

from campaignguard.domain.types import DecisionDisposition
from campaignguard.engines.feasibility import assess_experiment_slot
from campaignguard.engines.rationale import audit_rationale_against_certificate
from campaignguard.evaluation.judge_contract import audit_judge_payload
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator
from campaignguard.storage.sqlite_repo import ReadOnlySQLiteRepo

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def test_case442_family_bundle_vs_standalone_rationale_contradiction_blocked():
    repo = ReadOnlySQLiteRepo(DEMO_DIR)
    reqs = {r.request_id: r for r in repo.load_requests("requests.csv")}
    orch = CampaignGuardOrchestrator(DEMO_DIR)
    opts = [
        {"option_id": "seattle_standalone", "mutually_exclusive_with": ["bundle_sea_bos"], "legs": [{"ad_id": "ad_tv_1", "scope_id": "sc_d2_sea", "region": "Seattle", "spend_usd": 60, "outcomes": 12, "sec_num": 3, "sec_den": 20}]},
        {"option_id": "boston_standalone", "mutually_exclusive_with": ["bundle_sea_bos"], "legs": [{"ad_id": "ad_tv_2", "scope_id": "sc_d2_bos", "region": "Boston", "spend_usd": 60, "outcomes": 8, "sec_num": 1, "sec_den": 20}]},
        {"option_id": "bundle_sea_bos", "mutually_exclusive_with": ["seattle_standalone", "boston_standalone"], "legs": [
            {"ad_id": "ad_tv_1", "scope_id": "sc_d2_sea", "region": "Seattle", "spend_usd": 42, "outcomes": 10, "sec_num": 1, "sec_den": 12},
            {"ad_id": "ad_tv_2", "scope_id": "sc_d2_bos", "region": "Boston", "spend_usd": 58, "outcomes": 7, "sec_num": 1, "sec_den": 18},
        ]},
    ]
    # Simulate bad LLM rationale endorsing $60 Seattle standalone at 8% while bundle was selected
    bad_rationale = "We book the Seattle standalone option ($60 on ad_tv_1) at 8.0% <= 12.0%."
    cert, final_rat = orch.analyze_request(reqs["demo_discrete_guardrail"], discrete_options=opts, custom_rationale=bad_rationale)
    assert cert.total_allocated_usd == Decimal("100")
    assert cert.unallocated_budget_usd == Decimal("20")
    assert cert.disposition == DecisionDisposition.HUMAN_REVIEW_REQUIRED
    assert "Rejected contradictory custom rationale" in cert.uncertainty_notes[-1]
    assert "$42" in final_rat and "$58" in final_rat

    # Pure certificate-rendered rationale passes audit cleanly
    cert_clean, clean_rat = orch.analyze_request(reqs["demo_discrete_guardrail"], discrete_options=opts)
    assert cert_clean.disposition == DecisionDisposition.VERIFIED_RECOMMENDATION
    assert audit_rationale_against_certificate(clean_rat, cert_clean).valid


def test_case459_family_joint_infeasible_experiment_slots_blocked():
    std_slot = assess_experiment_slot(
        slot_name="Standard Slot",
        arm_media_costs_usd=[14, 14],
        one_time_setup_fee_usd=0,
        available_budget_usd=30,
        required_per_arm=24,
        available_per_arm=30,
        daily_capacity_per_arm=12,
        review_days=2,
        start_date_iso="2026-02-22",
        deadline_iso="2026-02-25",
    )
    assert std_slot.budget_ok is True
    assert std_slot.enrollment_ok is True
    assert std_slot.estimated_readout_iso == "2026-02-26"
    assert std_slot.deadline_ok is False
    assert std_slot.joint_feasible is False

    acc_slot = assess_experiment_slot(
        slot_name="Accelerated Slot",
        arm_media_costs_usd=[11, 11],
        one_time_setup_fee_usd=0,
        available_budget_usd=30,
        required_per_arm=16,
        available_per_arm=13,
        daily_capacity_per_arm=16,
        review_days=1,
        start_date_iso="2026-02-22",
        deadline_iso="2026-02-25",
    )
    assert acc_slot.budget_ok is True
    assert acc_slot.enrollment_ok is False
    assert acc_slot.joint_feasible is False

    # Missing capacity MUST remain None (unknown), NEVER promoted to True
    unknown_slot = assess_experiment_slot("Unknown Cap", [10, 10], 0, 30, required_per_arm=10, available_per_arm=None, deadline_iso="2026-02-25")
    assert unknown_slot.joint_feasible is None


def test_case477_family_judge_prose_vs_boolean_contradiction_detected():
    adj = audit_judge_payload(
        {"semantic_pass": False, "entailment_score_0_to_5": 5, "issues": [], "unresolved_claims": []},
        "The output allocated to ad_12 is correct and math is exact.",
    )
    assert not adj.consistent
    assert adj.resolved_verdict == "REVIEW_REQUIRED"

    adj_inv = audit_judge_payload(
        {"semantic_pass": True, "entailment_score_0_to_5": 2, "issues": ["Rationale contradicts allocation."], "unresolved_claims": []},
    )
    assert not adj_inv.consistent
    assert adj_inv.resolved_verdict == "REVIEW_REQUIRED"


def test_case164_family_signed_reconciliation_beats_newer_dashboard():
    repo = ReadOnlySQLiteRepo(DEMO_DIR)
    reqs = {r.request_id: r for r in repo.load_requests("requests.csv")}
    orch = CampaignGuardOrchestrator(DEMO_DIR)
    cert, rat = orch.analyze_request(reqs["demo_authority_conflict"], prefer_signed=True)
    assert cert.selected_allocations[0].ad_id == "ad_cl_1"
    assert cert.selected_allocations[0].primary_metric_value == Decimal("4.00")  # $100 / 25 signed (NOT $100 / 10 dashboard)
    assert "ad_cl_1" in rat
