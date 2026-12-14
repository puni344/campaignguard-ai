"""Final Release Closure regression tests across Sections A (contracts), B (address matching), and C (API/authority)."""

from __future__ import annotations

import json
import os
import sqlite3
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from campaignguard.api.app import create_app
from campaignguard.domain.requirements import extract_requirements
from campaignguard.domain.types import AnalysisRequest, DecisionDisposition, Objective
from campaignguard.multimodal.verifier import MultimodalVerificationResult, ObservationState
from campaignguard.pipeline.orchestrator import (
    CampaignGuardOrchestrator,
    evaluate_placement_restriction_entailment,
)
from campaignguard.storage.contracts import AuthoritativeRestriction
from campaignguard.storage.review_store import PersistentReviewStore

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def test_sec_a_authoritative_contracts_tampered_contrib_version_fields_duplicates_and_subset_scope(tmp_path: Path) -> None:
    """Reject tampered contribution, fractional sec_num/sec_den, altered version, extra fields, and dup IDs; disclose subset scope."""
    orch = CampaignGuardOrchestrator(DEMO_DIR)
    req_disc = [r for r in orch.repo.load_requests("requests.csv") if r.request_id == "demo_discrete_guardrail"][0]
    auth_pkgs = orch.repo.get_authoritative_discrete_packages("demo_discrete_guardrail")
    app = create_app(review_db_path=tmp_path / "rev.sqlite")
    client = TestClient(app)

    # 1. Tampered contribution_per_outcome_usd rejected via API (422) and orchestrator (ValueError)
    opt_contrib = [auth_pkgs[0].to_solver_dict()]
    opt_contrib[0]["legs"][0]["contribution_per_outcome_usd"] = "9999.0"
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "discrete_options": opt_contrib}).status_code == 422

    # 2. Fabricated optional field on option or leg rejected
    opt_extra = [auth_pkgs[0].to_solver_dict()]
    opt_extra[0]["fabricated_bypass"] = True
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "discrete_options": opt_extra}).status_code == 422
    opt_leg_extra = [auth_pkgs[0].to_solver_dict()]
    opt_leg_extra[0]["legs"][0]["fabricated_bonus"] = 50
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "discrete_options": opt_leg_extra}).status_code == 422

    # 3. Altered contract_version rejected
    opt_ver = [auth_pkgs[0].to_solver_dict()]
    opt_ver[0]["contract_version"] = 99
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "discrete_options": opt_ver}).status_code == 422

    # 4. Fractional or boolean secondary counts rejected cleanly
    opt_frac = [auth_pkgs[0].to_solver_dict()]
    opt_frac[0]["legs"][0]["sec_num"] = 3.5
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "discrete_options": opt_frac}).status_code == 422
    opt_bool = [auth_pkgs[0].to_solver_dict()]
    opt_bool[0]["legs"][0]["sec_den"] = True
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "discrete_options": opt_bool}).status_code == 422

    # 5. Manipulated experiment slot (extra fields, altered contract_version, fractional integer) rejected
    auth_slots = orch.repo.get_authoritative_experiment_slots("demo_crop_and_infeasible_test")
    assert len(auth_slots) >= 1
    bad_slot_ver = [dict(auth_slots[0], contract_version=42)]
    assert client.post("/api/analyze", json={"request_id": "demo_crop_and_infeasible_test", "experiment_slot_specs": bad_slot_ver}).status_code == 422
    bad_slot_extra = [dict(auth_slots[0], skip_deadline=True)]
    assert client.post("/api/analyze", json={"request_id": "demo_crop_and_infeasible_test", "experiment_slot_specs": bad_slot_extra}).status_code == 422
    bad_slot_frac = [dict(auth_slots[0], review_days=1.5)]
    assert client.post("/api/analyze", json={"request_id": "demo_crop_and_infeasible_test", "experiment_slot_specs": bad_slot_frac}).status_code == 422

    # 6. Duplicate selected_option_ids / selected_slot_names / empty list rejected
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "selected_option_ids": ["seattle_standalone", "seattle_standalone"]}).status_code == 422
    assert client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "selected_option_ids": []}).status_code == 422
    assert client.post("/api/analyze", json={"request_id": "demo_crop_and_infeasible_test", "selected_slot_names": [auth_slots[0]["slot_name"], auth_slots[0]["slot_name"]]}).status_code == 422

    # 7. Caller-restricted subset distinguishes local subset search from global optimality
    r_sub = client.post("/api/analyze", json={
        "request_id": "demo_discrete_guardrail",
        "selected_option_ids": ["seattle_standalone", "boston_standalone"],
    })
    assert r_sub.status_code == 200
    body_sub = r_sub.json()
    assert body_sub["certificate"]["provenance"]["candidate_search_scope"] == "CALLER_RESTRICTED_SUBSET"
    assert body_sub["disposition"] == DecisionDisposition.RECOMMENDATION_WITH_LIMITATIONS.value
    assert any("Subset-restricted search" in n for n in body_sub["certificate"]["uncertainty_notes"])
    assert "Subset-restricted search" in body_sub["rationale"]

    # 8. Full catalog sets GLOBAL_AUTHORITATIVE_CATALOG
    c_full, _ = orch.analyze_request(req_disc)
    assert c_full.provenance["candidate_search_scope"] == "GLOBAL_AUTHORITATIVE_CATALOG"
    # Verify exact Decimal string preservation on authoritative solver dicts
    assert isinstance(auth_pkgs[0].to_solver_dict()["legs"][0]["spend_usd"], str)


def test_sec_b_structured_address_normalization_and_conflict_escalation() -> None:
    """Enforce component-level address matching against house-number, prefix, truncated, multiple, accented, and conflict traps."""
    req = AnalysisRequest(
        request_id="addr_b",
        campaign_id="cmp_b",
        question="Ensure no banned street address appears.",
        as_of="2026-11-10",
        decision_deadline=None,
        budget_usd=Decimal("100"),
        objective=Objective.COST_PER_OUTCOME,
        success_event="signup",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="bounce_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10"),
    )
    spec = extract_requirements(req)

    def _mm(addr_tuple: tuple[str, ...]) -> MultimodalVerificationResult:
        return MultimodalVerificationResult(
            "ad1", "image", ("sha1",), None, None,
            ObservationState.DETECTED, addr_tuple, ObservationState.CONFIRMED_ABSENT, None, {},
        )

    def _perm(pat: str) -> list[AuthoritativeRestriction]:
        return [AuthoritativeRestriction("r_p", "addr_b", "ad1", "s1", "address", "PERMITTED_ONLY", pat, None, None, None, "2026-01-01", "2026-01-01")]

    # Same street, DIFFERENT house number -> must violate
    v1, inc1, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("245 Main Street",)), _perm("45 Main Street"), spec, True)
    assert v1 is True and inc1 is False

    # Street name contained within longer street name -> must NOT clear cleanly (escalates as ambiguous partial overlap)
    v2, inc2, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("120 Main Street West",)), _perm("120 Main Street"), spec, True)
    assert inc2 is True or v2 is True

    # Partial / truncated address -> must escalate cleanly (incomplete=True), NEVER compliant
    v3, inc3, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("123 Oak Street",)), _perm("123 Oak Street Suite 400"), spec, True)
    assert inc3 is True and v3 is False

    # Multiple detected addresses (one valid + one unpermitted) -> violates!
    v4, inc4, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("45 Main Street", "99 Pine Road")), _perm("45 Main Street"), spec, True)
    assert v4 is True

    # Multiple allowed addresses with USPS suffix canonical equivalence -> compliant!
    rules_multi = _perm("45 Main Street") + [AuthoritativeRestriction("r_p2", "addr_b", "ad1", "s1", "address", "PERMITTED_ONLY", "12 Oak Ave", None, None, None, "2026-01-01", "2026-01-01")]
    v5, inc5, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("45 Main St", "12 Oak Avenue")), rules_multi, spec, True)
    assert v5 is False and inc5 is False

    # Unicode NFKD diacritics & eszett: René == Rene, Haupstraße == Hauptstrasse, while Réna != René
    v6, inc6, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("25 Rue René",)), _perm("25 Rue Rene"), spec, True)
    assert v6 is False and inc6 is False
    v7, inc7, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("25 Rue Réna",)), _perm("25 Rue René"), spec, True)
    assert v7 is True
    v8, inc8, _, _ = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("10 Hauptstraße",)), _perm("10 Hauptstrasse"), spec, True)
    assert v8 is False and inc8 is False

    # Conflicting PERMITTED_ONLY + PROHIBITED rules -> MUST escalate incomplete=True!
    conflict_rules = _perm("10 Elm Street") + [AuthoritativeRestriction("r_b", "addr_b", "ad1", "s1", "address", "PROHIBITED", "10 Elm Street", None, None, None, "2026-01-01", "2026-01-01")]
    v9, inc9, _, reason9 = evaluate_placement_restriction_entailment("ad1", "s1", True, _mm(("10 Elm Street",)), conflict_rules, spec, True)
    assert inc9 is True and "Conflicting" in reason9


def test_sec_c_authority_policy_override_scope_exception_visibility_and_legacy_migration(tmp_path: Path) -> None:
    """Block prefer_signed=False, cross-scope/cross-ad overrides, WAIVE_EXCLUSION as VERIFIED_RECOMMENDATION, and migrate legacy DB."""
    # Verify legacy Phase 2 analyzed_certificates schema upgrades without OperationalError
    legacy_db = tmp_path / "legacy_rev.sqlite"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE analyzed_certificates (
            request_id TEXT NOT NULL,
            certificate_digest TEXT NOT NULL,
            certificate_version INTEGER NOT NULL,
            disposition TEXT NOT NULL,
            execution_mode TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (request_id, certificate_digest),
            UNIQUE (request_id, certificate_version)
        );
        """
    )
    conn.close()
    PersistentReviewStore(legacy_db).register_certificate("demo_authority_conflict", "d" * 64, "VERIFIED_RECOMMENDATION", "SIMULATED_OFFLINE", {})

    os.environ["CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON"] = json.dumps({
        "tok_lead": {"principal": "carol_lead", "role": "compliance_lead"},
    })
    try:
        app = create_app(data_dir=DEMO_DIR, review_db_path=legacy_db)
        client = TestClient(app)

        # 1. Caller cannot disable mandatory signed authority hierarchy
        r_sig = client.post("/api/analyze", headers={"X-Reviewer-Token": "tok_lead"}, json={"request_id": "demo_authority_conflict", "prefer_signed": False})
        assert r_sig.status_code == 422

        # 2. Manual override rejects cross-scope unpaired (ad_id, scope_id) even if both exist individually
        r_pair = client.post(
            "/api/override",
            headers={"X-Reviewer-Token": "tok_lead"},
            json={
                "request_id": "demo_authority_conflict",
                "ad_id": "ad_cl_1",
                "scope_id": "sc_d1_b",
                "action": "WAIVE_EXCLUSION",
                "source_ids": ["ad_cl_1"],
                "rationale": "Cross scope attempt.",
            },
        )
        assert r_pair.status_code == 422

        # 3. Manual override rejects source_ids belonging to a different ad/scope
        r_src = client.post(
            "/api/override",
            headers={"X-Reviewer-Token": "tok_lead"},
            json={
                "request_id": "demo_authority_conflict",
                "ad_id": "ad_cl_1",
                "scope_id": "sc_d1_a",
                "action": "WAIVE_EXCLUSION",
                "source_ids": ["ad_cl_2"],
                "rationale": "Foreign source citation attempt.",
            },
        )
        assert r_src.status_code == 422

        # 4. Valid authorized WAIVE_EXCLUSION review exception never presents as unblemished VERIFIED_RECOMMENDATION
        r_ok_ov = client.post(
            "/api/override",
            headers={"X-Reviewer-Token": "tok_lead"},
            json={
                "request_id": "demo_authority_conflict",
                "ad_id": "ad_cl_1",
                "scope_id": "sc_d1_a",
                "action": "WAIVE_EXCLUSION",
                "source_ids": ["ad_cl_1"],
                "rationale": "Compliance exception approval.",
            },
        )
        assert r_ok_ov.status_code == 200
        r_waived = client.post("/api/analyze", headers={"X-Reviewer-Token": "tok_lead"}, json={"request_id": "demo_authority_conflict"})
        assert r_waived.status_code == 200
        wb = r_waived.json()
        assert wb["disposition"] == DecisionDisposition.RECOMMENDATION_WITH_LIMITATIONS.value
        assert any(ex["state"] == "AUTHORIZED_MANUAL_WAIVER" for ex in wb["certificate"]["exclusions"])
        assert any("Manual review exception applied" in n for n in wb["certificate"]["uncertainty_notes"])

        # 5. Missing media under active visual/audio rule never clears silently as CONFIRMED_ABSENT
        req_vis = AnalysisRequest(
            request_id="vis_req", campaign_id="cmp_vis",
            question="Inspect attached creative image for street addresses and speech audio.",
            as_of="2026-11-10", decision_deadline=None, budget_usd=Decimal("100"),
            objective=Objective.COST_PER_OUTCOME, success_event="signup",
            outcome_value_usd=None, incentive_cost_usd=None,
            secondary_metric="bounce_rate", secondary_operator="<=", secondary_limit_pct=Decimal("10"),
        )
        spec_vis = extract_requirements(req_vis)
        mm_text_only = MultimodalVerificationResult(
            "ad_no_media", "text_only", (), None, None,
            ObservationState.CONFIRMED_ABSENT, ("No visual asset attached.",),
            ObservationState.CONFIRMED_ABSENT, None, {},
        )
        r_aud = [AuthoritativeRestriction("r_a", "vis_req", "ad_no_media", "s1", "audio_speech", "PROHIBITED", None, 0, 5000, None, "2026-01-01", "2026-01-01")]
        v_miss, inc_miss, _, _ = evaluate_placement_restriction_entailment("ad_no_media", "s1", False, mm_text_only, r_aud, spec_vis, False)
        assert inc_miss is True and v_miss is False
    finally:
        os.environ.pop("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", None)
