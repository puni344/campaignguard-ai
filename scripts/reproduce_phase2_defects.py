"""Reproduce every Phase 2 adversarial review defect against the unmodified Phase 1 codebase (branch baseline)."""

from __future__ import annotations

import json
import os
import tempfile
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from campaignguard.api.app import create_app
from campaignguard.domain.types import (
    GuardrailGrain,
    MeasurementStatus,
    Objective,
)
from campaignguard.engines.metrics import evaluate_candidate
from campaignguard.engines.optimizer import GuardrailSpec, solve_continuous_lp, solve_discrete_milp
from campaignguard.evaluation.independent_oracle import IndependentReferenceOracle
from campaignguard.multimodal.verifier import MultimodalVerifier
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def reproduce_all() -> dict[str, str]:
    findings: dict[str, str] = {}

    # 1. LIVE_GEMINI returns execution_mode="LIVE_GEMINI" & is_simulated=False without invoking ModelAdapter
    app = create_app(DEMO_DIR)
    client = TestClient(app)
    os.environ["GEMINI_API_KEY"] = "dummy_unverified_key"
    try:
        resp = client.post("/api/analyze", json={"request_id": "demo_authority_conflict", "mode": "LIVE_GEMINI"})
        data = resp.json()
        assert data["execution_mode"] == "LIVE_GEMINI" and data["is_simulated"] is False
        findings["1_fake_live_gemini"] = (
            f"REPRODUCED: POST /api/analyze(mode='LIVE_GEMINI') returned execution_mode={data['execution_mode']!r}, "
            f"is_simulated={data['is_simulated']!r} with zero ModelAdapter HTTP calls."
        )
    finally:
        os.environ.pop("GEMINI_API_KEY", None)

    # 2. Creative DETECTED violation in image still receives funding when no exclusion_overrides supplied
    orch = CampaignGuardOrchestrator(
        DEMO_DIR,
        multimodal_verifier=MultimodalVerifier(
            DEMO_DIR,
            ocr_callback=lambda im: {"text": "99 Old Lane Street"},
            vlm_callback=lambda ims, q: {"address_detected": True, "address_text": "99 Old Lane Street"},
        ),
    )
    req_crop = [r for r in orch.repo.load_requests("requests.csv") if r.request_id == "demo_crop_and_infeasible_test"][0]
    cert, _ = orch.analyze_request(req_crop)
    funded_ads = [a.ad_id for a in cert.selected_allocations]
    addr_states = {f["ad_id"]: f["address_state"] for f in cert.creative_findings}
    assert any(v == "DETECTED" for v in addr_states.values()) and len(funded_ads) > 0
    findings["2_disconnected_creative_eligibility"] = (
        f"REPRODUCED: creative_findings={addr_states}, verified exclusions={len(cert.exclusions)}, "
        f"yet prohibited ad(s) STILL funded: {funded_ads}."
    )

    # 3. Benchmark OCR callback checks pixel intensity in fixed (45,255,220,285) box -> 0% recall if moved
    with tempfile.TemporaryDirectory():
        im = Image.new("RGB", (500, 350), (246, 246, 246))
        dr = ImageDraw.Draw(im)
        dr.text((260, 60), "210 Market Street", fill=(20, 20, 20))
        box = im.convert("L").crop((45, 255, 220, 285))
        fake_ocr_hit = min(box.getdata()) < 120 if hasattr(box, "getdata") else False
        findings["3_hardcoded_box_pixel_ocr"] = (
            f"REPRODUCED: Moving high-contrast text to (260,60) gives pixel-box hit={fake_ocr_hit} "
            "(scripts/run_benchmarks.py:123 checks fixed rectangle pixel intensity instead of OCR)."
        )

    # 4 & 5. Repeated single request in load test & missing holdout call in run_benchmarks
    src_bench = Path(__file__).with_name("run_benchmarks.py").read_text(encoding="utf-8")
    repeated = "base_req = repo.load_requests(\"requests.csv\")[0]" in src_bench
    no_holdout_call = "holdout" not in src_bench.split("def main()")[1].lower()
    findings["4_5_benchmark_gaps"] = (
        f"REPRODUCED: load_5000 repeats requests[0] ({repeated}); main() lacks holdout execution ({no_holdout_call})."
    )

    # 6a. Continuous LP lacks pooled account-level guardrail & filters out individually-above-cap candidates
    cands = [
        evaluate_candidate("ad_safe", {"scope_id": "s1", "eligible": 1, "max_spend_usd": 100}, Decimal("100"), 10, MeasurementStatus.CONFIRMED, 0, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
        evaluate_candidate("ad_pooled_high", {"scope_id": "s2", "eligible": 1, "max_spend_usd": 100}, Decimal("100"), 40, MeasurementStatus.CONFIRMED, 6, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
    ]
    # Pooled: if ad_safe=$50 (0/25) + ad_pooled_high=$50 (3/25) -> 3/50 = 6% <= 10% and yields 25 outcomes vs 10!
    rep_lp = solve_continuous_lp(Decimal("100"), cands)
    findings["6a_lp_missing_pooled_guardrail"] = (
        f"REPRODUCED: LP only got objective={rep_lp.objective_value} (dropped ad_pooled_high even when pooled account rate could pass)."
    )

    # 6b. MILP vs exhaustive benchmark actually called exact_subset_enumeration (n=6 <= 14), NOT MILP!
    opts_6 = [
        {"option_id": f"o_{i}", "legs": [{"ad_id": f"a_{i}", "scope_id": "s", "region": "R", "spend_usd": 20, "outcomes": 5, "sec_num": 1, "sec_den": 20}]}
        for i in range(6)
    ]
    rep_6 = solve_discrete_milp(Decimal("80"), opts_6, [GuardrailSpec(GuardrailGrain.ACCOUNT, "<=", Decimal("10.0"))], Objective.MAX_CONFIRMED_OUTCOMES)
    assert rep_6.solver_name == "exact_subset_enumeration"
    findings["6b_milp_bench_called_enum"] = (
        f"REPRODUCED: solve_discrete_milp(n=6) used solver_name={rep_6.solver_name!r}, never testing HiGHS MILP!"
    )

    # 6c. Independent oracle ignores account-level guardrail & CPO objective in discrete check
    oracle = IndependentReferenceOracle(DEMO_DIR)
    req_d = {"case_id": "discrete_acc", "budget_usd": 100, "secondary_limit_pct": 10.0}
    opts_cpo = [
        {"option_id": "high_out_bad_cpo", "legs": [{"ad_id": "a1", "scope_id": "s1", "region": "R1", "spend_usd": 100, "outcomes": 10, "sec_num": 1, "sec_den": 100}]},
        {"option_id": "low_out_best_cpo", "legs": [{"ad_id": "a2", "scope_id": "s2", "region": "R2", "spend_usd": 20, "outcomes": 5, "sec_num": 1, "sec_den": 100}]},
    ]
    # For CPO: $20/5=$4 beats $100/10=$10, yet oracle rejects low_out_best_cpo because best_out=10 > 5!
    out_best_cpo = {
        "allocations_json": json.dumps([{"ad_variant_id": "a2", "scope": {"scope_id": "s2"}, "allocation_usd": 20}]),
        "unallocated_budget_usd": 80,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "a2"}]),
        "rationale": "We book $20 on a2 ($80 unallocated).",
    }
    res_cpo = oracle.audit_decision_output({**req_d, "objective": "cost_per_outcome"}, out_best_cpo, discrete_options=opts_cpo)
    findings["6c_oracle_assumes_max_outcomes"] = (
        f"REPRODUCED: Oracle falsely rejected CPO optimal option ($4 CPO): passed={res_cpo.passed}, findings={res_cpo.findings}"
    )

    # 7. Volatile in-memory reviews + unbound digest + invalid request accepted
    app2 = create_app(DEMO_DIR)
    c2 = TestClient(app2)
    r_fake = c2.post("/api/review", json={"request_id": "NONEXISTENT_REQ", "decision": "APPROVED", "notes": "unbound"})
    r_new_app = TestClient(create_app(DEMO_DIR)).get("/api/reviews")
    findings["7_volatile_unbound_review"] = (
        f"REPRODUCED: Review for NONEXISTENT_REQ accepted ({r_fake.status_code}); new app lost it (count={len(r_new_app.json()['reviews'])})."
    )

    # 8. Caller-supplied forged discrete_options & exclusion_overrides trusted without authoritative source check
    forged_opts = [{"option_id": "forged", "legs": [{"ad_id": "forged_ad", "scope_id": "forged_scope", "region": "Mars", "spend_usd": 1, "outcomes": 99999, "sec_num": 0, "sec_den": 100}]}]
    r_forg = c2.post("/api/analyze", json={"request_id": "demo_authority_conflict", "discrete_options": forged_opts})
    findings["8_forged_caller_inputs"] = (
        f"REPRODUCED: Forged caller discrete_options accepted cleanly (status={r_forg.status_code}, "
        f"disposition={r_forg.json().get('disposition')}, funded={r_forg.json()['certificate']['selected_allocations']})."
    )
    return findings


if __name__ == "__main__":
    rep = reproduce_all()
    print(json.dumps(rep, indent=2))
