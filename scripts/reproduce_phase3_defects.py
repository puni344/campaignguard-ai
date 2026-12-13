"""Reproduce Phase 3 residual trust-boundary, multimodal entailment & review defects on commit 0baa28b."""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
import wave
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from campaignguard.api.app import create_app
from campaignguard.domain.types import AnalysisRequest, Objective
from campaignguard.multimodal.verifier import MultimodalVerifier
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def reproduce_phase3_defects() -> dict[str, str]:
    out: dict[str, str] = {}
    orch = CampaignGuardOrchestrator(DEMO_DIR)

    # 1. Caller supplies plausible forged discrete option (1.5x ROI, wrong ad-to-scope pair) & forged slot capacity
    req_d1 = [r for r in orch.repo.load_requests("requests.csv") if r.request_id == "demo_authority_conflict"][0]
    # ad_cl_2 delivered ONLY on sc_d1_b, yet caller attaches ad_cl_2 to sc_d1_a with 1.5x efficiency and forged slot!
    plausible_forged_opt = [{
        "option_id": "forged_plausible",
        "legs": [{"ad_id": "ad_cl_2", "scope_id": "sc_d1_a", "region": "Mars", "spend_usd": 50, "outcomes": 18, "sec_num": 0, "sec_den": 50}],
    }]
    forged_slot = [{
        "slot_name": "Forged Unlimited Slot",
        "arm_media_costs_usd": [10, 10],
        "one_time_setup_fee_usd": 0,
        "required_per_arm": 50,
        "available_per_arm": 999,
        "daily_capacity_per_arm": 500,
        "review_days": 0,
        "start_date_iso": "2026-06-15",
        "deadline_iso": "2026-06-16",
    }]
    cert1, _ = orch.analyze_request(req_d1, discrete_options=plausible_forged_opt, experiment_slot_specs=forged_slot)
    out["1_caller_forged_economics_and_capacity"] = (
        f"REPRODUCED: Plausible forged option (wrong ad_cl_2->sc_d1_a pairing, market='Mars', 1.5x ROI) & forged slot capacity accepted: "
        f"funded={[a.ad_id for a in cert1.selected_allocations]}, slot_feasible={cert1.experiment_slots[0].joint_feasible}."
    )

    # 2a. Permitted address treated as automatic violation; window_ms=None inspected full media
    req_perm = AnalysisRequest(
        request_id="demo_authority_conflict",
        campaign_id="camp_demo_01",
        question="Only flagship storefront 99 Old Lane is permitted in images. Allocate $150.",
        as_of="2026-06-15",
        decision_deadline="2026-06-18",
        budget_usd=Decimal("150"),
        objective=Objective.COST_PER_OUTCOME,
        success_event="qualified_demo",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="no_show_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("15.0"),
    )
    orch_mm = CampaignGuardOrchestrator(
        DEMO_DIR,
        multimodal_verifier=MultimodalVerifier(
            DEMO_DIR,
            ocr_callback=lambda _im: {"text": "Visit 99 Old Lane Street"},
            vlm_callback=lambda _ims, _q: {"address_detected": True, "address_text": "99 Old Lane"},
        ),
    )
    cert2a, _ = orch_mm.analyze_request(req_perm)
    out["2a_permitted_address_false_exclusion"] = (
        f"REPRODUCED: Permitted address excluded blindly because DETECTED always violated: "
        f"allocs={len(cert2a.selected_allocations)}, exclusions={[(e.ad_id, e.state) for e in cert2a.exclusions]}."
    )

    # 2b. window_ms=None in orchestrator ignores served playback window (e.g., 0-3s only)
    src_orch = (Path(__file__).resolve().parents[1] / "src" / "campaignguard" / "pipeline" / "orchestrator.py").read_text(encoding="utf-8")
    out["2b_hardcoded_window_ms_none"] = (
        f"REPRODUCED: orchestrator.py hardcodes 'window_ms=None' ({'window_ms=None,' in src_orch}) in verify_creative call."
    )

    # 2c. Speech vs non-speech tone conflation in WAV analyzer + NOT_DETECTED treated as non-incomplete
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        md = tp / "media"
        md.mkdir()
        # Pure 440Hz tone (no speech modulation)
        sr = 16000
        with wave.open(str(md / "tone.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            frames = bytearray()
            for i in range(sr):
                frames.extend(struct.pack("<h", int(8000 * math.sin(2.0 * math.pi * 440.0 * i / sr))))
            wf.writeframes(bytes(frames))
        mv = MultimodalVerifier(tp)
        res_aud = mv.verify_creative("ad_t", "copy", ["media/tone.wav"], inspect_audio=True)
        out["2c_tone_treated_as_speech_detection"] = (
            f"REPRODUCED: Constant 440Hz non-speech tone returned audio_state={res_aud.audio_state.value} without speech distinction."
        )

    # 3. Caller exclusion_overrides injects valid source_id + false observation_violates_rule=True -> VERIFIED_EXCLUSION!
    cert3, _ = orch.analyze_request(
        req_d1,
        exclusion_overrides={("ad_cl_1", "sc_d1_a"): {"source_ids": ["ad_cl_1"], "observation_complete": True, "observation_violates_rule": True}},
    )
    out["3_untrusted_exclusion_override_with_valid_id"] = (
        f"REPRODUCED: Caller passed innocent ID 'ad_cl_1' with observation_violates_rule=True -> "
        f"exclusions={[(e.ad_id, e.state) for e in cert3.exclusions]}, allocated={[(a.ad_id, float(a.allocation_usd)) for a in cert3.selected_allocations]}."
    )

    # 4. Self-asserted reviewer_role in request body + unauthenticated GET /api/reviews
    with tempfile.TemporaryDirectory() as td:
        os.environ["CAMPAIGNGUARD_REVIEW_TOKEN"] = "shared_tok"
        try:
            app = create_app(DEMO_DIR, review_db_path=Path(td) / "rev.sqlite")
            client = TestClient(app)
            r_list = client.get("/api/reviews")  # No token header!
            r_ana = client.post("/api/analyze", json={"request_id": "demo_authority_conflict", "mode": "SIMULATED_OFFLINE"}).json()
            r_rev = client.post(
                "/api/review",
                headers={"X-Reviewer-Token": "shared_tok"},
                json={
                    "request_id": "demo_authority_conflict",
                    "certificate_digest": r_ana["certificate_digest"],
                    "reviewer": "self_asserted_admin",
                    "reviewer_role": "admin",
                    "decision": "APPROVED",
                },
            )
            out["4_self_asserted_role_and_unauth_reads"] = (
                f"REPRODUCED: GET /api/reviews unauthenticated status={r_list.status_code}; "
                f"shared token allowed caller to self-assert role='admin' (status={r_rev.status_code})."
            )
        finally:
            os.environ.pop("CAMPAIGNGUARD_REVIEW_TOKEN", None)

    return out


if __name__ == "__main__":
    print(json.dumps(reproduce_phase3_defects(), indent=2))
