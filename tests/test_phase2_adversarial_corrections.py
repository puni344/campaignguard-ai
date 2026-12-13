"""Phase 2 Adversarial Corrections Regression Suite (Defects 1 through 8)."""

from __future__ import annotations

import json
import tempfile
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from campaignguard.domain.types import GuardrailGrain, MeasurementStatus, Objective
from campaignguard.engines.metrics import evaluate_candidate
from campaignguard.engines.optimizer import GuardrailSpec, solve_continuous_lp, solve_discrete_milp
from campaignguard.evaluation.holdout_runner import run_locked_holdout_evaluation
from campaignguard.evaluation.independent_oracle import IndependentReferenceOracle
from campaignguard.multimodal.ocr_backend import RapidOcrEngine
from campaignguard.multimodal.verifier import MultimodalVerifier
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def test_defect2_creative_detection_automatically_blocks_optimal_ad_without_overrides():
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


def test_defect5_blind_locked_holdout_and_cross_family_mutations_pass():
    """Independently authored 8-scenario blind holdout + cross-family mutations achieve 100% pass & detection."""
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
    # ad_high alone violates 10% (12% > 10%), so best pooled account mix spends $16.67 on ad_safe (0/50) + $83.33 on ad_high (6/50) -> 10.0% pooled -> ~35.00 outcomes vs 10.00!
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

    # Suboptimal option must be rejected by oracle on cost_per_outcome
    out_sub = {
        "allocations_json": json.dumps([{"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": 100}]),
        "unallocated_budget_usd": 0,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "a1"}]),
        "rationale": "We book $100 on a1.",
    }
    res_sub = oracle.audit_decision_output(req_d, out_sub, discrete_options=opts_cpo)
    assert not res_sub.passed and res_sub.verdict == "FAIL_FINANCIAL"


def test_defect8_untrusted_empty_exclusion_override_and_forged_efficiency_blocked():
    """Caller-forged high efficiency (>5x DB baseline) is rejected; forged empty exclusion never blocks eligible ad."""
    orch = CampaignGuardOrchestrator(DEMO_DIR)
    req_d1 = [r for r in orch.repo.load_requests("requests.csv") if r.request_id == "demo_authority_conflict"][0]

    # Empty cited exclusion override must become INSUFFICIENT_EVIDENCE / REVIEW_REQUIRED (never VERIFIED_EXCLUSION)
    cert, _ = orch.analyze_request(
        req_d1,
        exclusion_overrides={("ad_cl_1", "sc_d1_a"): {"source_ids": [], "observation_violates_rule": True}},
    )
    assert any(ex.ad_id == "ad_cl_1" and ex.state != "VERIFIED_EXCLUSION" for ex in cert.exclusions)

    # Forged efficiency >5x historical raises ValueError
    with tempfile.TemporaryDirectory():
        try:
            orch.analyze_request(
                req_d1,
                discrete_options=[{
                    "option_id": "forged_roi",
                    "legs": [{"ad_id": "ad_cl_1", "scope_id": "sc_d1_a", "spend_usd": 10, "outcomes": 500, "sec_num": 0, "sec_den": 50}],
                }],
            )
            raise AssertionError("Expected ValueError on forged >5x discrete efficiency")
        except ValueError as exc:
            assert "exceeds authoritative baseline" in str(exc)
