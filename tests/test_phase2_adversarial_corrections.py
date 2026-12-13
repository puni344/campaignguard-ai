"""Phase 2 + Phase 3 Regression Suite covering creative auto-blocking, OCR, LP/MILP, and strict trust."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from campaignguard.domain.types import AnalysisRequest, GuardrailGrain, MeasurementStatus, Objective
from campaignguard.engines.metrics import evaluate_candidate
from campaignguard.engines.optimizer import GuardrailSpec, solve_continuous_lp, solve_discrete_milp
from campaignguard.evaluation.holdout_runner import run_locked_holdout_evaluation
from campaignguard.evaluation.independent_oracle import IndependentReferenceOracle
from campaignguard.multimodal.ocr_backend import RapidOcrEngine
from campaignguard.multimodal.verifier import MultimodalVerifier
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def test_defect2_creative_detection_automatically_blocks_optimal_ad_under_prohibited_rule():
    """Ad with highest efficiency whose image shows a prohibited street address MUST be excluded cleanly."""
    orch = CampaignGuardOrchestrator(
        DEMO_DIR,
        multimodal_verifier=MultimodalVerifier(
            DEMO_DIR,
            ocr_callback=lambda _im: {"text": "Visit 99 Old Lane Street"},
            vlm_callback=lambda _ims, _q: {"address_detected": True, "address_text": "99 Old Lane Street"},
        ),
    )
    req_crop = [r for r in orch.repo.load_requests("requests.csv") if r.request_id == "demo_crop_and_infeasible_test"][0]
    cert, _ = orch.analyze_request(req_crop)
    assert cert.selected_allocations == ()
    assert any(ex.state == "VERIFIED_EXCLUSION" and ex.ad_id == "ad_cn_1" for ex in cert.exclusions)
    assert cert.unallocated_budget_usd == req_crop.budget_usd


def test_defect3_genuine_rapidocr_reads_offset_and_rotated_text():
    """RapidOcrEngine detects moved + tilted street addresses across entire frame (no fixed box)."""
    im = Image.new("RGB", (640, 420), (245, 245, 245))
    dr = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        f = ImageFont.load_default(size=26)
    dr.text((260, 70), "210 Market Street", fill=(20, 20, 20), font=f)
    im = im.rotate(-8, fillcolor=(245, 245, 245))
    out = RapidOcrEngine().extract_text(im)
    assert "Market" in out["text"] and "Street" in out["text"]


def test_defect5_internal_adversarial_regression_suite_passes():
    """Internally authored 8-scenario adversarial regression + cross-family mutations pass cleanly."""
    rep = run_locked_holdout_evaluation()
    assert rep["holdout_scenarios"] == 8
    assert rep["holdout_passed"] == 8, rep
    assert rep["false_rejections"] == 0, rep
    assert rep["escaped_corruptions"] == 0, rep


def test_defect6a_continuous_lp_pooled_account_blend_retains_marginal_candidate():
    """Individually above-cap candidate (12% > 10%) is legally blended with 0% candidate to hit pooled <= 10%."""
    cands = [
        evaluate_candidate("ad_safe", {"scope_id": "s1", "eligible": 1, "max_spend_usd": 100}, Decimal("100"), 10, MeasurementStatus.CONFIRMED, 0, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
        evaluate_candidate("ad_high", {"scope_id": "s2", "eligible": 1, "max_spend_usd": 100}, Decimal("100"), 40, MeasurementStatus.CONFIRMED, 6, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
    ]
    rep = solve_continuous_lp(
        Decimal("100"),
        cands,
        guardrails=[GuardrailSpec(GuardrailGrain.ACCOUNT, "<=", Decimal("10.0"))],
    )
    assert rep.solver_status == "OPTIMAL"
    assert rep.exact_decimal_verified is True
    assert rep.objective_value > Decimal("34.00")


def test_defect6b_force_milp_and_oracle_cpo_and_account_pooled_checks():
    """Verify force_milp invokes scipy_highs_milp cleanly on COST_PER_OUTCOME and oracle checks pooled+CPO."""
    opts_cpo = [
        {"option_id": "high_out_bad_cpo", "legs": [{"ad_id": "a1", "scope_id": "s1", "region": "R1", "spend_usd": 100, "outcomes": 10, "sec_num": 1, "sec_den": 100}]},
        {"option_id": "low_out_best_cpo", "legs": [{"ad_id": "a2", "scope_id": "s2", "region": "R2", "spend_usd": 20, "outcomes": 5, "sec_num": 1, "sec_den": 100}]},
    ]
    rep = solve_discrete_milp(
        Decimal("100"),
        opts_cpo,
        [GuardrailSpec(GuardrailGrain.ACCOUNT, "<=", Decimal("10.0"))],
        Objective.COST_PER_OUTCOME,
        force_milp=True,
    )
    assert rep.solver_name == "scipy_highs_milp"
    assert rep.selected_option_ids == ("low_out_best_cpo",)

    oracle = IndependentReferenceOracle(DEMO_DIR)
    req_d = {"case_id": "discrete_cpo", "budget_usd": 100, "secondary_limit_pct": 10.0, "objective": "cost_per_outcome"}
    out_best = {
        "allocations_json": json.dumps([{"ad_variant_id": "a2", "scope": {"scope_id": "s2"}, "allocation_usd": 20}]),
        "unallocated_budget_usd": 80,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "a2"}]),
        "rationale": "We book $20 on a2 ($80 unallocated).",
    }
    assert oracle.audit_decision_output(req_d, out_best, discrete_options=opts_cpo).passed

    out_sub = {
        "allocations_json": json.dumps([{"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": 100}]),
        "unallocated_budget_usd": 0,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "a1"}]),
        "rationale": "We book $100 on a1.",
    }
    res_sub = oracle.audit_decision_output(req_d, out_sub, discrete_options=opts_cpo)
    assert not res_sub.passed and res_sub.verdict == "FAIL_FINANCIAL"


def test_defect8_plausible_forged_membership_and_unverified_caller_contract_rejected():
    """Plausible forged ad-to-scope pairing, fabricated market, and unverified caller contracts rejected cleanly."""
    orch = CampaignGuardOrchestrator(DEMO_DIR)
    req_d1 = [r for r in orch.repo.load_requests("requests.csv") if r.request_id == "demo_authority_conflict"][0]

    # Default strict mode blocks caller-supplied discrete options when no DB contract exists
    try:
        orch.analyze_request(
            req_d1,
            discrete_options=[{
                "option_id": "forged_plausible",
                "legs": [{"ad_id": "ad_cl_1", "scope_id": "sc_d1_a", "region": "Northeast", "spend_usd": 50, "outcomes": 18, "sec_num": 0, "sec_den": 50}],
            }],
        )
        raise AssertionError("Expected ValueError rejecting unverified caller discrete options")
    except ValueError as exc:
        assert "authoritative discrete package" in str(exc).lower()

    # Even with allow_caller_contract_overrides=True, mismatched ad-to-scope pairing (ad_cl_2 on sc_d1_a) rejected
    try:
        orch.analyze_request(
            req_d1,
            discrete_options=[{
                "option_id": "wrong_pair",
                "legs": [{"ad_id": "ad_cl_2", "scope_id": "sc_d1_a", "region": "Northeast", "spend_usd": 50, "outcomes": 10, "sec_num": 0, "sec_den": 50}],
            }],
            allow_caller_contract_overrides=True,
        )
        raise AssertionError("Expected ValueError rejecting invalid ad-to-scope membership")
    except ValueError as exc:
        assert "ad-to-scope membership" in str(exc)

    # Confirm type check still compiles cleanly with AnalysisRequest import
    assert isinstance(req_d1, AnalysisRequest)
