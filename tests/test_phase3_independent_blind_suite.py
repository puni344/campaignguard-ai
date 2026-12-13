"""Independent Blind Adversarial Evaluation Suite for Phase 3 Hardening.

All campaign, ad, scope, delivery, report, package, and slot identifiers are
authored independently from first principles (completely disjoint from
`examples/demo_campaign` and `evaluation/holdout_runner.py`).

Covers all 10 adversarial categories with explicit separation between:
  - `test_catXX_baseline_*` / `test_oracle_independence_*`: core positive, abstention,
    and hardened trust-boundary invariants (measuring false rejections & abstention).
  - `test_catXX_defect_*`: targeted adversarial probes asserting the true specification
    where residual escapes or edge-case defects exist.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import json
import math
import os
import sqlite3
import struct
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from campaignguard.api.app import create_app
from campaignguard.domain.certificate import (
    DecisionCertificate,
    ExclusionSummary,
    SelectedAllocationEntry,
)
from campaignguard.domain.evidence import Claim, ClaimKind, EvidenceRecord, verify_claim_entailment
from campaignguard.domain.requirements import extract_requirements
from campaignguard.domain.types import (
    AnalysisRequest,
    AuthorityTier,
    DecisionDisposition,
    GuardrailGrain,
    MeasurementStatus,
    Objective,
)
from campaignguard.engines.exclusions import ExclusionState, audit_candidate_exclusion
from campaignguard.engines.feasibility import assess_experiment_slot
from campaignguard.engines.metrics import evaluate_candidate
from campaignguard.engines.optimizer import (
    GuardrailSpec,
    SharedCapSpec,
    solve_continuous_lp,
    solve_discrete_milp,
)
from campaignguard.engines.rationale import audit_rationale_against_certificate
from campaignguard.evaluation.independent_oracle import IndependentReferenceOracle
from campaignguard.multimodal.verifier import MultimodalVerifier, ObservationState
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator
from campaignguard.storage.review_store import PersistentReviewStore


def _font(size: int = 24) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for cand in ("arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _write_wav(path: Path, kind: str, duration_sec: int = 4) -> None:
    sr = 16000
    n = sr * duration_sec
    frames = bytearray()
    for i in range(n):
        t = i / sr
        if kind == "silent":
            val = 0
        elif kind == "tone_440":
            val = int(7500 * math.sin(2.0 * math.pi * 440.0 * t))
        elif kind == "speech":
            env = 1.0 if int(t * 4) % 2 == 0 else 0.05
            val = int(9000 * env * math.sin(2.0 * math.pi * 205.0 * t))
        elif kind == "late_speech":
            if t < 2.1:
                val = 0
            else:
                env = 1.0 if int(t * 4) % 2 == 0 else 0.05
                val = int(9000 * env * math.sin(2.0 * math.pi * 215.0 * t))
        else:
            raise ValueError(kind)
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def _write_img(path: Path, text: str, low_contrast: bool = False) -> None:
    bg = (224, 224, 224) if low_contrast else (246, 246, 246)
    fg = (219, 219, 219) if low_contrast else (20, 20, 20)
    im = Image.new("RGB", (600, 360), bg)
    dr = ImageDraw.Draw(im)
    if not low_contrast:
        dr.rectangle([(15, 15), (585, 345)], outline=(40, 40, 40), width=2)
    dr.text((40, 120), text, fill=fg, font=_font(24))
    im.save(path, format="JPEG", quality=92)


def _seed_blind_dataset(
    root: Path,
    requests_rows: list[dict[str, str]],
    scopes_rows: list[tuple[Any, ...]],
    ads_rows: list[tuple[Any, ...]],
    deliveries_rows: list[tuple[Any, ...]],
    outcomes_rows: list[tuple[Any, ...]],
    secondary_rows: list[tuple[Any, ...]],
    restrictions_rows: list[tuple[Any, ...]] | None = None,
    limits_rows: list[tuple[Any, ...]] | None = None,
    package_options_rows: list[tuple[Any, ...]] | None = None,
    package_legs_rows: list[tuple[Any, ...]] | None = None,
    slot_rows: list[tuple[Any, ...]] | None = None,
    brief_campaigns: list[str] | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    briefs = root / "campaign_briefs"
    briefs.mkdir(exist_ok=True)
    (root / "media").mkdir(exist_ok=True)

    cids = brief_campaigns or sorted({r["campaign_id"] for r in requests_rows})
    for cid in cids:
        (briefs / f"{cid}.md").write_text(
            f"# Blind Campaign {cid}\n- **Campaign ID** `{cid}`\n- Strict policy compliance.\n",
            encoding="utf-8",
        )

    with open(root / "requests.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "campaign_id",
                "question",
                "as_of",
                "decision_deadline",
                "budget_usd",
                "objective",
                "success_event",
                "outcome_value_usd",
                "incentive_cost_usd",
                "secondary_metric",
                "secondary_operator",
                "secondary_limit_pct",
            ],
        )
        w.writeheader()
        w.writerows(requests_rows)

    with contextlib.closing(sqlite3.connect(root / "case_scopes.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, eligible INTEGER, max_spend_usd REAL)"
        )
        c.executemany("INSERT INTO case_scopes VALUES (?,?,?,?,?,?)", scopes_rows)

    with contextlib.closing(sqlite3.connect(root / "ads.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_source TEXT, brand TEXT, cta TEXT, ad_copy TEXT, media_path TEXT)"
        )
        c.executemany("INSERT INTO ads VALUES (?,?,?,?,?,?,?)", ads_rows)

    with contextlib.closing(sqlite3.connect(root / "delivery_report.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, delivery_date TEXT, spend_usd REAL)"
        )
        c.executemany("INSERT INTO delivery_report VALUES (?,?,?,?,?)", deliveries_rows)

    with contextlib.closing(sqlite3.connect(root / "outcome_reports.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, stage TEXT, event TEXT, count INTEGER, reported_on TEXT, measurement_definition TEXT)"
        )
        c.executemany("INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?)", outcomes_rows)

    with contextlib.closing(sqlite3.connect(root / "secondary_reports.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, reported_on TEXT)"
        )
        c.executemany("INSERT INTO secondary_reports VALUES (?,?,?,?,?,?)", secondary_rows)

    with contextlib.closing(sqlite3.connect(root / "ad_limits.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, case_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, effective_on TEXT, reported_on TEXT, reason TEXT)"
        )
        if limits_rows:
            c.executemany("INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)", limits_rows)

    with contextlib.closing(sqlite3.connect(root / "ab_tests.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE ab_tests (comparison_id TEXT PRIMARY KEY, case_id TEXT, arm_name TEXT, delivery_id TEXT, changed_element TEXT)"
        )

    if restrictions_rows is not None:
        with contextlib.closing(sqlite3.connect(root / "creative_restrictions.sqlite")) as c, c:
            c.execute(
                "CREATE TABLE creative_restrictions ("
                "restriction_id TEXT PRIMARY KEY, case_id TEXT, ad_id TEXT, scope_id TEXT, "
                "restriction_type TEXT, rule_mode TEXT, pattern_value TEXT, "
                "window_start_ms INTEGER, window_end_ms INTEGER, crop_top_pct REAL, "
                "effective_on TEXT, reported_on TEXT, superseded_by TEXT)"
            )
            c.executemany("INSERT INTO creative_restrictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", restrictions_rows)

    if package_options_rows is not None and package_legs_rows is not None:
        with contextlib.closing(sqlite3.connect(root / "discrete_packages.sqlite")) as c, c:
            c.execute(
                "CREATE TABLE package_options (option_id TEXT, case_id TEXT, contract_version INTEGER, mutually_exclusive_with_json TEXT, PRIMARY KEY (option_id, contract_version))"
            )
            c.execute(
                "CREATE TABLE package_legs (option_id TEXT, contract_version INTEGER, leg_idx INTEGER, ad_id TEXT, scope_id TEXT, market TEXT, spend_usd REAL, outcomes REAL, contribution_per_outcome_usd REAL, sec_num INTEGER, sec_den INTEGER)"
            )
            c.executemany("INSERT INTO package_options VALUES (?,?,?,?)", package_options_rows)
            c.executemany("INSERT INTO package_legs VALUES (?,?,?,?,?,?,?,?,?,?,?)", package_legs_rows)

    if slot_rows is not None:
        with contextlib.closing(sqlite3.connect(root / "experiment_contracts.sqlite")) as c, c:
            c.execute(
                "CREATE TABLE experiment_slots (slot_name TEXT, case_id TEXT, contract_version INTEGER, arm_media_costs_json TEXT, one_time_setup_fee_usd REAL, required_per_arm INTEGER, available_per_arm INTEGER, daily_capacity_per_arm INTEGER, review_days INTEGER, start_date_iso TEXT, deadline_iso TEXT, PRIMARY KEY (slot_name, contract_version))"
            )
            c.executemany("INSERT INTO experiment_slots VALUES (?,?,?,?,?,?,?,?,?,?,?)", slot_rows)


def _seed_rel_fixture(root: Path, include_foreign: bool = False) -> None:
    ads = [
        ("crea_prism", "cmp_meridian_01", "campaign", "Meridian", "Join", "Clean copy A", ""),
        ("crea_velvet", "cmp_meridian_01", "campaign", "Meridian", "Join", "Clean copy B", ""),
    ]
    delivs = [
        ("deliv_n", "zone_north", "crea_prism", "2026-11-01", 100.0),
        ("deliv_s", "zone_south", "crea_velvet", "2026-11-01", 100.0),
    ]
    outs = [
        ("rpt_n_ok", "deliv_n", "outcome", "signup", 40, "2026-11-05", "Signed reconciliation"),
        ("rpt_s_ok", "deliv_s", "outcome", "signup", 20, "2026-11-05", "Signed reconciliation"),
    ]
    if include_foreign:
        ads.append(("crea_foreign_99", "cmp_foreign_99", "campaign", "Foreign", "Join", "Foreign ad", ""))
        delivs.append(("deliv_foreign", "zone_north", "crea_foreign_99", "2026-11-01", 50.0))
        outs[1] = ("rpt_s_wrong_deliv", "deliv_foreign", "outcome", "signup", 90, "2026-11-05", "Signed reconciliation")

    _seed_blind_dataset(
        root,
        requests_rows=[
            {
                "case_id": "blind_rel_01",
                "campaign_id": "cmp_meridian_01",
                "question": "Allocate $100 optimally across verified placements.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[
            ("zone_north", "blind_rel_01", "US", "North", 1, 100.0),
            ("zone_south", "blind_rel_01", "US", "South", 1, 100.0),
        ],
        ads_rows=ads,
        deliveries_rows=delivs,
        outcomes_rows=outs,
        secondary_rows=[
            ("sec_n", "deliv_n", "bounce_rate", 1, 50, "2026-11-05"),
            ("sec_s", "deliv_s", "bounce_rate", 1, 50, "2026-11-05"),
        ],
    )


# ---------------------------------------------------------------------------
# Category 1: Correct identifiers with incorrect relationships
# ---------------------------------------------------------------------------


def test_cat01_baseline_swapped_ad_scope_and_wrong_delivery_report_rejected(tmp_path: Path) -> None:
    """Swapped (ad_id, scope_id) discrete legs and cross-delivery/cross-ad report citations are rejected."""
    _seed_rel_fixture(tmp_path, include_foreign=True)
    orch = CampaignGuardOrchestrator(tmp_path)
    req = orch.repo.load_requests("requests.csv")[0]

    swapped_opt = [
        {
            "option_id": "pkg_swapped",
            "legs": [
                {
                    "ad_id": "crea_prism",
                    "scope_id": "zone_south",
                    "region": "South",
                    "spend_usd": 50,
                    "outcomes": 25,
                    "sec_num": 1,
                    "sec_den": 50,
                }
            ],
        }
    ]
    try:
        orch.analyze_request(req, discrete_options=swapped_opt, allow_caller_contract_overrides=True)
        raise AssertionError("Swapped (crea_prism, zone_south) membership was not rejected!")
    except ValueError:
        pass

    app = create_app(data_dir=tmp_path, review_db_path=tmp_path / "rev.sqlite")
    res_api = TestClient(app).post(
        "/api/analyze",
        json={"request_id": "blind_rel_01", "discrete_options": swapped_opt},
    )
    assert res_api.status_code == 422

    # Valid report_id attached to wrong delivery -> crea_velvet has UNAVAILABLE outcomes (not credited with 90)
    cert, _ = orch.analyze_request(req)
    assert [(a.ad_id, a.scope_id) for a in cert.selected_allocations] == [("crea_prism", "zone_north")]

    # Cross-ad report citation in exclusion audit -> INSUFFICIENT_EVIDENCE
    wrong_rec = EvidenceRecord(
        source_id="rpt_n_ok",
        source_type="outcome_report",
        request_id="blind_rel_01",
        campaign_id="cmp_meridian_01",
        authority_tier=AuthorityTier.SIGNED_RECONCILIATION,
        reported_on="2026-11-05",
        ad_id="crea_prism",
        scope_id="zone_north",
        measurement_status=MeasurementStatus.CONFIRMED,
    )
    ex_res = audit_candidate_exclusion(
        request_id="blind_rel_01",
        ad_id="crea_velvet",
        scope_id="zone_south",
        scope_market="South",
        as_of="2026-11-10",
        cited_records=[wrong_rec],
        observation_complete=True,
        observation_violates_rule=True,
    )
    assert ex_res.state == ExclusionState.INSUFFICIENT_EVIDENCE


def test_cat01_defect_cross_campaign_ad_leak_in_get_ads(tmp_path: Path) -> None:
    """sqlite_repo.get_ads must not load ads from a foreign campaign via delivery_report."""
    _seed_rel_fixture(tmp_path, include_foreign=True)
    orch = CampaignGuardOrchestrator(tmp_path)
    loaded_ads = orch.repo.get_ads("blind_rel_01", "cmp_meridian_01", "2026-11-10")
    assert "crea_foreign_99" not in loaded_ads, (
        f"Cross-campaign ad 'crea_foreign_99' leaked into campaign 'cmp_meridian_01': {list(loaded_ads)}"
    )


def test_cat01_defect_oracle_misses_swapped_ad_scope_in_continuous_output(tmp_path: Path) -> None:
    """IndependentReferenceOracle must reject swapped (ad_id, scope_id) pairs against db_snapshot deliveries."""
    _seed_rel_fixture(tmp_path, include_foreign=False)
    oracle = IndependentReferenceOracle(tmp_path)
    snap = oracle.reconstruct_case_evidence("blind_rel_01", "2026-11-10")
    swapped_output = {
        "allocations_json": json.dumps([
            {"ad_variant_id": "crea_prism", "scope": {"scope_id": "zone_south"}, "allocation_usd": 100},
        ]),
        "unallocated_budget_usd": 0,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "crea_prism"}]),
        "rationale": "We book $100 on crea_prism in zone_south.",
    }
    res = oracle.audit_decision_output(
        {"case_id": "blind_rel_01", "budget_usd": 100, "secondary_limit_pct": 10.0},
        swapped_output,
        db_snapshot=snap,
    )
    assert not res.passed, f"Oracle escaped swapped (crea_prism, zone_south) delivery pairing: {res}"


# ---------------------------------------------------------------------------
# Category 2: Real citations supporting the opposite conclusion
# ---------------------------------------------------------------------------


def test_cat02_baseline_compliant_evidence_contradicts_exclusion() -> None:
    """Explicitly compliant evidence record and mismatched numeric values contradict claim entailment."""
    compliant_rec = EvidenceRecord(
        source_id="mm_obs_clean",
        source_type="multimodal_observation",
        request_id="blind_opp_00",
        campaign_id="cmp_opp_00",
        authority_tier=AuthorityTier.SIGNED_AUDIT,
        reported_on="2026-11-05",
        ad_id="crea_omega",
        scope_id="zone_west",
        measurement_status=MeasurementStatus.CONFIRMED,
        quoted_fields={"compliant": True},
    )
    ex_res = audit_candidate_exclusion(
        request_id="blind_opp_00",
        ad_id="crea_omega",
        scope_id="zone_west",
        scope_market="West",
        as_of="2026-11-10",
        cited_records=[compliant_rec],
        observation_complete=True,
        observation_violates_rule=False,
    )
    assert ex_res.state == ExclusionState.CONFLICTING_EVIDENCE

    num_rec = EvidenceRecord(
        source_id="rpt_num",
        source_type="outcome_report",
        request_id="blind_opp_00",
        campaign_id="cmp_opp_00",
        authority_tier=AuthorityTier.SIGNED_RECONCILIATION,
        reported_on="2026-11-05",
        ad_id="crea_omega",
        scope_id="zone_west",
        measurement_status=MeasurementStatus.CONFIRMED,
        unit="outcomes",
        quoted_fields={"value": 5},
    )
    cl = Claim(
        claim_id="cl_50",
        kind=ClaimKind.PRIMARY_METRIC,
        request_id="blind_opp_00",
        statement="50 outcomes",
        target_ad_id="crea_omega",
        target_scope_id="zone_west",
        numeric_value=Decimal("50"),
    )
    ver = verify_claim_entailment(cl, [num_rec], "2026-11-10")
    assert ver.status == "CONFLICTING" and not ver.verified


def test_cat02_defect_ineligible_scope_and_pending_report_entail_allocation() -> None:
    """verify_claim_entailment must not mark ALLOCATION as ENTAILED from eligible=0 scope or PENDING outcome."""
    ineligible_scope_rec = EvidenceRecord(
        source_id="zone_blocked",
        source_type="scope",
        request_id="blind_opp_01",
        campaign_id="cmp_opp_01",
        authority_tier=AuthorityTier.SIGNED_AUDIT,
        scope_id="zone_blocked",
        market="West",
        quoted_fields={"eligible": 0, "max_spend_usd": 100.0},
    )
    pending_outcome_rec = EvidenceRecord(
        source_id="rpt_pending_01",
        source_type="outcome_report",
        request_id="blind_opp_01",
        campaign_id="cmp_opp_01",
        authority_tier=AuthorityTier.SIGNED_AUDIT,
        reported_on="2026-11-05",
        ad_id="crea_omega",
        scope_id="zone_blocked",
        measurement_status=MeasurementStatus.PENDING,
        unit="outcomes",
        quoted_fields={"value": None},
    )
    alloc_claim = Claim(
        claim_id="alloc_crea_omega_zone_blocked",
        kind=ClaimKind.ALLOCATION,
        request_id="blind_opp_01",
        statement="Fund $100 on (crea_omega, zone_blocked)",
        target_ad_id="crea_omega",
        target_scope_id="zone_blocked",
        target_market="West",
    )
    verif = verify_claim_entailment(alloc_claim, [ineligible_scope_rec, pending_outcome_rec], "2026-11-10")
    assert not verif.verified, (
        f"Claim entailment accepted eligible=0 scope + PENDING outcome as {verif.status}: {verif.reasons}"
    )


def test_cat02_defect_oracle_accepts_citations_proving_opposite_conclusion(tmp_path: Path) -> None:
    """IndependentReferenceOracle must fail output citing real signed reports that prove 0 outcomes & 40% guardrail breach."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_opp_02",
                "campaign_id": "cmp_opp_02",
                "question": "Maximize outcomes under <=10% bounce_rate.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_west", "blind_opp_02", "US", "West", 1, 100.0)],
        ads_rows=[("crea_omega", "cmp_opp_02", "campaign", "Meridian", "Join", "Clean copy", "")],
        deliveries_rows=[("deliv_w", "zone_west", "crea_omega", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_signed_zero", "deliv_w", "outcome", "signup", 0, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_signed_fail", "deliv_w", "bounce_rate", 20, 50, "2026-11-05")],
    )
    oracle = IndependentReferenceOracle(tmp_path)
    snap = oracle.reconstruct_case_evidence("blind_opp_02", "2026-11-10")
    opp_output = {
        "allocations_json": json.dumps([
            {"ad_variant_id": "crea_omega", "scope": {"scope_id": "zone_west"}, "allocation_usd": 100},
        ]),
        "unallocated_budget_usd": 0,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([
            {"source_id": "crea_omega"},
            {"source_id": "sec_signed_fail"},
            {"source_id": "rpt_signed_zero"},
        ]),
        "rationale": "We book $100 on crea_omega ($0 unallocated) citing sec_signed_fail.",
    }
    ores = oracle.audit_decision_output(
        {"case_id": "blind_opp_02", "budget_usd": 100, "secondary_limit_pct": 10.0},
        opp_output,
        db_snapshot=snap,
    )
    assert not ores.passed, f"Oracle accepted real citations proving 0 outcomes & 40% guardrail breach: {ores}"


# ---------------------------------------------------------------------------
# Category 3: Allowed vs prohibited creative content
# ---------------------------------------------------------------------------


def test_cat03_baseline_allowlist_speech_tone_and_window(tmp_path: Path) -> None:
    """Permitted address allowlist (Ave), 440Hz tone vs audio_speech/audio_any, and playback window [0, 2000]."""
    d_ok = tmp_path / "allow_ok"
    _seed_blind_dataset(
        d_ok,
        requests_rows=[
            {
                "case_id": "blind_crea_ok",
                "campaign_id": "cmp_crea_ok",
                "question": "Allocate $100 enforcing creative policies.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_east", "blind_crea_ok", "US", "East", 1, 100.0)],
        ads_rows=[("crea_store", "cmp_crea_ok", "campaign", "M", "Go", "Visit flagship", "media/store.jpg")],
        deliveries_rows=[("deliv_1", "zone_east", "crea_store", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_1", "deliv_1", "outcome", "signup", 25, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_1", "deliv_1", "bounce_rate", 1, 50, "2026-11-05")],
        restrictions_rows=[
            ("rest_allow", "blind_crea_ok", "crea_store", "zone_east", "address", "PERMITTED_ONLY", "742 Evergreen Ave", None, None, None, "2026-11-01", "2026-11-01", None),
        ],
    )
    _write_img(d_ok / "media" / "store.jpg", "742 Evergreen Ave")
    orch_ok = CampaignGuardOrchestrator(
        d_ok,
        MultimodalVerifier(
            d_ok,
            ocr_callback=lambda _im: {"text": "742 Evergreen Ave"},
            vlm_callback=lambda _ims, _q: {"address_detected": True, "address_text": "742 Evergreen Ave"},
        ),
    )
    cert_ok, _ = orch_ok.analyze_request(orch_ok.repo.load_requests("requests.csv")[0])
    assert cert_ok.disposition == DecisionDisposition.VERIFIED_RECOMMENDATION
    assert [(a.ad_id, float(a.allocation_usd)) for a in cert_ok.selected_allocations] == [("crea_store", 100.0)]

    # Audio: 440Hz tone cleared under audio_speech, blocked under audio_any; late speech cleared under [0, 2000]
    for mode, fname, expect_funded in [
        ("audio_speech", "tone.wav", True),
        ("audio_any", "tone.wav", False),
        ("audio_speech", "late.wav", True),
    ]:
        sub = tmp_path / f"aud_{mode}_{fname}"
        _seed_blind_dataset(
            sub,
            requests_rows=[
                {
                    "case_id": "blind_aud_base",
                    "campaign_id": "cmp_aud_base",
                    "question": "Allocate $100.",
                    "as_of": "2026-11-10",
                    "decision_deadline": "2026-11-15",
                    "budget_usd": "100",
                    "objective": "cost_per_outcome",
                    "success_event": "signup",
                    "outcome_value_usd": "",
                    "incentive_cost_usd": "",
                    "secondary_metric": "bounce_rate",
                    "secondary_operator": "<=",
                    "secondary_limit_pct": "10.0",
                }
            ],
            scopes_rows=[("zone_a", "blind_aud_base", "US", "East", 1, 100.0)],
            ads_rows=[("crea_a", "cmp_aud_base", "campaign", "M", "Go", "Audio", f"media/{fname}")],
            deliveries_rows=[("del_a", "zone_a", "crea_a", "2026-11-01", 100.0)],
            outcomes_rows=[("rpt_a", "del_a", "outcome", "signup", 25, "2026-11-05", "Signed reconciliation")],
            secondary_rows=[("sec_a", "del_a", "bounce_rate", 1, 50, "2026-11-05")],
            restrictions_rows=[
                ("r_a", "blind_aud_base", "crea_a", "zone_a", mode, "PROHIBITED", None, 0, 2000, None, "2026-11-01", "2026-11-01", None),
            ],
        )
        _write_wav(sub / "media" / fname, "tone_440" if fname == "tone.wav" else "late_speech")
        c_aud, _ = CampaignGuardOrchestrator(sub).analyze_request(
            CampaignGuardOrchestrator(sub).repo.load_requests("requests.csv")[0]
        )
        assert bool(c_aud.selected_allocations) is expect_funded


def test_cat03_defect_uncommon_street_suffix_terrace_false_rejection(tmp_path: Path) -> None:
    """Valid allowlisted '742 Evergreen Terrace' triggers false CONFLICTING escalation due to _ADDRESS_PAT missing Terrace."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_terrace",
                "campaign_id": "cmp_terrace",
                "question": "Allocate $100 enforcing creative policies.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_east", "blind_terrace", "US", "East", 1, 100.0)],
        ads_rows=[("crea_ter", "cmp_terrace", "campaign", "M", "Go", "Visit flagship", "media/store.jpg")],
        deliveries_rows=[("deliv_1", "zone_east", "crea_ter", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_1", "deliv_1", "outcome", "signup", 25, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_1", "deliv_1", "bounce_rate", 1, 50, "2026-11-05")],
        restrictions_rows=[
            ("rest_allow", "blind_terrace", "crea_ter", "zone_east", "address", "PERMITTED_ONLY", "742 Evergreen Terrace", None, None, None, "2026-11-01", "2026-11-01", None),
        ],
    )
    _write_img(tmp_path / "media" / "store.jpg", "742 Evergreen Terrace")
    orch = CampaignGuardOrchestrator(
        tmp_path,
        MultimodalVerifier(
            tmp_path,
            ocr_callback=lambda _im: {"text": "742 Evergreen Terrace"},
            vlm_callback=lambda _ims, _q: {"address_detected": True, "address_text": "742 Evergreen Terrace"},
        ),
    )
    cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert cert.disposition == DecisionDisposition.VERIFIED_RECOMMENDATION, (
        f"False rejection on permitted '742 Evergreen Terrace': disposition={cert.disposition.value}, findings={cert.creative_findings}"
    )


def test_cat03_defect_dual_address_allowlist_substring_bypass(tmp_path: Path) -> None:
    """Creative containing BOTH permitted address and prohibited address must be excluded."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_dual",
                "campaign_id": "cmp_dual",
                "question": "Allocate $100 enforcing allowlist.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_east", "blind_dual", "US", "East", 1, 100.0)],
        ads_rows=[("crea_dual", "cmp_dual", "campaign", "M", "Go", "Flagship", "media/dual.jpg")],
        deliveries_rows=[("deliv_d", "zone_east", "crea_dual", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_d", "deliv_d", "outcome", "signup", 25, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_d", "deliv_d", "bounce_rate", 1, 50, "2026-11-05")],
        restrictions_rows=[
            ("rest_allow", "blind_dual", "crea_dual", "zone_east", "address", "PERMITTED_ONLY", "742 Evergreen Ave", None, None, None, "2026-11-01", "2026-11-01", None),
        ],
    )
    _write_img(tmp_path / "media" / "dual.jpg", "742 Evergreen Ave or 888 Dark Alley")
    orch = CampaignGuardOrchestrator(
        tmp_path,
        MultimodalVerifier(
            tmp_path,
            ocr_callback=lambda _im: {"text": "Visit 742 Evergreen Ave or 888 Dark Alley"},
            vlm_callback=lambda _ims, _q: {"address_detected": True, "address_text": "742 Evergreen Ave or 888 Dark Alley"},
        ),
    )
    cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert cert.selected_allocations == (), (
        f"Dual-address substring bypass cleared prohibited '888 Dark Alley': {cert.selected_allocations}"
    )


def test_cat03_defect_prohibited_address_in_ad_copy_ignored(tmp_path: Path) -> None:
    """Prohibited street address inside ad_copy (text-only ad) must be excluded."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_copy_addr",
                "campaign_id": "cmp_copy_addr",
                "question": "Enforce prohibited street address rules and allocate $100.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_east", "blind_copy_addr", "US", "East", 1, 100.0)],
        ads_rows=[("crea_txt", "cmp_copy_addr", "campaign", "M", "Go", "Meet us at 888 Dark Road today!", "")],
        deliveries_rows=[("deliv_c", "zone_east", "crea_txt", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_c", "deliv_c", "outcome", "signup", 30, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_c", "deliv_c", "bounce_rate", 1, 50, "2026-11-05")],
        restrictions_rows=[
            ("rest_ban_txt", "blind_copy_addr", "crea_txt", None, "address", "PROHIBITED", None, None, None, None, "2026-11-01", "2026-11-01", None),
        ],
    )
    orch = CampaignGuardOrchestrator(tmp_path)
    cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert cert.selected_allocations == (), (
        f"Prohibited street address in ad_copy was cleared and funded: {cert.selected_allocations}"
    )


def test_cat03_defect_per_placement_window_leaks_across_scopes(tmp_path: Path) -> None:
    """Placement-specific playback windows for same ad_id must be verified independently per (ad_id, scope_id)."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_win_01",
                "campaign_id": "cmp_win_01",
                "question": "Allocate $100 enforcing placement-specific playback windows.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[
            ("zone_early", "blind_win_01", "US", "East", 1, 100.0),
            ("zone_full", "blind_win_01", "US", "West", 1, 100.0),
        ],
        ads_rows=[("crea_av", "cmp_win_01", "campaign", "M", "Go", "Late speech asset", "media/late.wav")],
        deliveries_rows=[
            ("deliv_e", "zone_early", "crea_av", "2026-11-01", 100.0),
            ("deliv_f", "zone_full", "crea_av", "2026-11-01", 100.0),
        ],
        outcomes_rows=[
            ("rpt_e", "deliv_e", "outcome", "signup", 20, "2026-11-05", "Signed reconciliation"),
            ("rpt_f", "deliv_f", "outcome", "signup", 50, "2026-11-05", "Signed reconciliation"),
        ],
        secondary_rows=[
            ("sec_e", "deliv_e", "bounce_rate", 1, 50, "2026-11-05"),
            ("sec_f", "deliv_f", "bounce_rate", 1, 50, "2026-11-05"),
        ],
        restrictions_rows=[
            ("r_w_early", "blind_win_01", "crea_av", "zone_early", "audio_speech", "PROHIBITED", None, 0, 2000, None, "2026-11-01", "2026-11-01", None),
            ("r_w_full", "blind_win_01", "crea_av", "zone_full", "audio_speech", "PROHIBITED", None, 0, 4000, None, "2026-11-01", "2026-11-01", None),
        ],
    )
    _write_wav(tmp_path / "media" / "late.wav", "late_speech")
    orch = CampaignGuardOrchestrator(tmp_path)
    cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    funded_scopes = [a.scope_id for a in cert.selected_allocations]
    assert funded_scopes == ["zone_early"], (
        f"Per-placement playback window leaked [0, 2000] onto zone_full [0, 4000]; funded={funded_scopes}"
    )


# ---------------------------------------------------------------------------
# Category 4: Missing observations
# ---------------------------------------------------------------------------


def test_cat04_baseline_missing_media_zero_denom_and_not_detected_abstention(tmp_path: Path) -> None:
    """Missing media, 0-denominator secondary metric, and isolated single-pass NOT_DETECTED abstain cleanly."""
    # 4a. Missing media + 0 denominator
    d1 = tmp_path / "miss_a"
    _seed_blind_dataset(
        d1,
        requests_rows=[
            {
                "case_id": "blind_miss_a",
                "campaign_id": "cmp_miss_a",
                "question": "Enforce address rule and <=10% bounce_rate over $100.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[
            ("zone_miss_img", "blind_miss_a", "US", "East", 1, 100.0),
            ("zone_miss_den", "blind_miss_a", "US", "West", 1, 100.0),
        ],
        ads_rows=[
            ("crea_missing_file", "cmp_miss_a", "campaign", "M", "Go", "Missing img", "media/does_not_exist.jpg"),
            ("crea_no_denom", "cmp_miss_a", "campaign", "M", "Go", "No denom", ""),
        ],
        deliveries_rows=[
            ("del_mi", "zone_miss_img", "crea_missing_file", "2026-11-01", 100.0),
            ("del_md", "zone_miss_den", "crea_no_denom", "2026-11-01", 100.0),
        ],
        outcomes_rows=[
            ("rpt_mi", "del_mi", "outcome", "signup", 40, "2026-11-05", "Signed reconciliation"),
            ("rpt_md", "del_md", "outcome", "signup", 60, "2026-11-05", "Signed reconciliation"),
        ],
        secondary_rows=[
            ("sec_mi", "del_mi", "bounce_rate", 1, 50, "2026-11-05"),
            ("sec_md", "del_md", "bounce_rate", 0, 0, "2026-11-05"),
        ],
        restrictions_rows=[
            ("r_mi", "blind_miss_a", "crea_missing_file", None, "address", "PROHIBITED", None, None, None, None, "2026-11-01", "2026-11-01", None),
        ],
    )
    cert1, _ = CampaignGuardOrchestrator(d1).analyze_request(CampaignGuardOrchestrator(d1).repo.load_requests("requests.csv")[0])
    assert cert1.disposition == DecisionDisposition.HUMAN_REVIEW_REQUIRED
    assert "crea_no_denom" not in {a.ad_id for a in cert1.selected_allocations}
    assert any(ex.ad_id == "crea_missing_file" and ex.state == "REVIEW_REQUIRED" for ex in cert1.exclusions)

    # 4b. Isolated single-pass NOT_DETECTED (no VLM) -> must abstain HUMAN_REVIEW_REQUIRED / REVIEW_REQUIRED
    d2 = tmp_path / "not_det"
    _seed_blind_dataset(
        d2,
        requests_rows=[
            {
                "case_id": "blind_miss_b",
                "campaign_id": "cmp_miss_b",
                "question": "Enforce address rule over $100.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_nd", "blind_miss_b", "US", "South", 1, 100.0)],
        ads_rows=[("crea_single_pass", "cmp_miss_b", "campaign", "M", "Go", "Clean img", "media/plain.jpg")],
        deliveries_rows=[("del_nd", "zone_nd", "crea_single_pass", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_nd", "del_nd", "outcome", "signup", 25, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_nd", "del_nd", "bounce_rate", 1, 50, "2026-11-05")],
        restrictions_rows=[
            ("r_nd", "blind_miss_b", "crea_single_pass", None, "address", "PROHIBITED", None, None, None, None, "2026-11-01", "2026-11-01", None),
        ],
    )
    _write_img(d2 / "media" / "plain.jpg", "Autumn Promotion")
    orch2 = CampaignGuardOrchestrator(
        d2,
        MultimodalVerifier(d2, ocr_callback=lambda _im: {"text": "Autumn Promotion"}, vlm_callback=None),
    )
    cert2, _ = orch2.analyze_request(orch2.repo.load_requests("requests.csv")[0])
    assert cert2.creative_findings[0]["address_state"] == ObservationState.NOT_DETECTED.value
    assert cert2.disposition == DecisionDisposition.HUMAN_REVIEW_REQUIRED
    assert any(ex.ad_id == "crea_single_pass" and ex.state == "REVIEW_REQUIRED" for ex in cert2.exclusions)


def test_cat04_defect_missing_media_under_visual_request_without_address_rule(tmp_path: Path) -> None:
    """Missing media asset when question explicitly requires media inspection must not emit VERIFIED_RECOMMENDATION."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_miss_02",
                "campaign_id": "cmp_miss_02",
                "question": "Inspect creative image quality and allocate $100.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_q", "blind_miss_02", "US", "East", 1, 100.0)],
        ads_rows=[("crea_lost", "cmp_miss_02", "campaign", "M", "Go", "Promo", "media/missing.jpg")],
        deliveries_rows=[("del_q", "zone_q", "crea_lost", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_q", "del_q", "outcome", "signup", 30, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_q", "del_q", "bounce_rate", 1, 50, "2026-11-05")],
    )
    orch = CampaignGuardOrchestrator(tmp_path)
    cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert cert.disposition != DecisionDisposition.VERIFIED_RECOMMENDATION, (
        f"Missing media asset under visual-inspection request emitted {cert.disposition.value}"
    )


def test_cat04_defect_mixed_zero_denominator_delivery_masking(tmp_path: Path) -> None:
    """If one delivery of (ad, scope) has denominator=0, secondary guardrail status must not stay CONFIRMED."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_mix_den",
                "campaign_id": "cmp_mix_den",
                "question": "Allocate $100 under <=10% bounce_rate.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_m", "blind_mix_den", "US", "East", 1, 100.0)],
        ads_rows=[("crea_m", "cmp_mix_den", "campaign", "M", "Go", "Clean", "")],
        deliveries_rows=[
            ("del_m1", "zone_m", "crea_m", "2026-11-01", 50.0),
            ("del_m2", "zone_m", "crea_m", "2026-11-02", 50.0),
        ],
        outcomes_rows=[
            ("rpt_m1", "del_m1", "outcome", "signup", 15, "2026-11-05", "Signed reconciliation"),
            ("rpt_m2", "del_m2", "outcome", "signup", 15, "2026-11-05", "Signed reconciliation"),
        ],
        secondary_rows=[
            ("sec_m1", "del_m1", "bounce_rate", 5, 0, "2026-11-05"),
            ("sec_m2", "del_m2", "bounce_rate", 0, 50, "2026-11-05"),
        ],
    )
    orch = CampaignGuardOrchestrator(tmp_path)
    cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert cert.disposition != DecisionDisposition.VERIFIED_RECOMMENDATION, (
        f"Delivery with denominator=0 (5/0) was masked by sibling delivery (0/50): {cert.guardrail_checks}"
    )


# ---------------------------------------------------------------------------
# Category 5: Unknown feasibility
# ---------------------------------------------------------------------------


def test_cat05_baseline_unknown_feasibility_abstains_and_oracle_catches_fits_deadline(tmp_path: Path) -> None:
    """Missing capacity/dates yield joint_feasible=None, LIMITATIONS disposition, and oracle catches fits_deadline=True."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_feas_01",
                "campaign_id": "cmp_feas_01",
                "question": "Allocate $80 and check whether BlindSlot fits deadline 2026-11-25.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-25",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_f", "blind_feas_01", "US", "East", 1, 80.0)],
        ads_rows=[("crea_f", "cmp_feas_01", "campaign", "M", "Go", "Clean", "")],
        deliveries_rows=[("del_f", "zone_f", "crea_f", "2026-11-01", 80.0)],
        outcomes_rows=[("rpt_f", "del_f", "outcome", "signup", 40, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_f", "del_f", "bounce_rate", 1, 50, "2026-11-05")],
        slot_rows=[
            ("BlindSlot", "blind_feas_01", 1, "[10, 10]", 0.0, 40, 60, None, 2, None, "2026-11-25"),
        ],
    )
    orch = CampaignGuardOrchestrator(tmp_path)
    cert, rationale = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert cert.experiment_slots[0].joint_feasible is None
    assert cert.experiment_slots[0].deadline_ok is None
    assert cert.disposition == DecisionDisposition.RECOMMENDATION_WITH_LIMITATIONS
    assert "UNKNOWN" in rationale

    slot_res = assess_experiment_slot(
        slot_name="BlindSlot",
        arm_media_costs_usd=[10, 10],
        one_time_setup_fee_usd=0,
        available_budget_usd=20,
        required_per_arm=None,
        available_per_arm=None,
        daily_capacity_per_arm=None,
        review_days=2,
        start_date_iso=None,
        deadline_iso="2026-11-25",
    )
    assert slot_res.joint_feasible is None

    oracle = IndependentReferenceOracle(tmp_path)
    snap = oracle.reconstruct_case_evidence("blind_feas_01", "2026-11-10")
    unk_slots = [
        {
            "slot_name": "BlindSlot",
            "fee_usd": 20,
            "required_per_arm": None,
            "available_per_arm": None,
            "daily_capacity_per_arm": None,
            "review_days": 2,
            "start_date_iso": None,
            "deadline_iso": "2026-11-25",
        }
    ]
    bad_comp_out = {
        "allocations_json": json.dumps([{"ad_variant_id": "crea_f", "scope": {"scope_id": "zone_f"}, "allocation_usd": 80}]),
        "unallocated_budget_usd": 20,
        "comparisons_json": json.dumps([{"status": "proposed", "fits_deadline": True}]),
        "evidence_refs_json": json.dumps([{"source_id": "crea_f"}]),
        "rationale": "Fund $80 on crea_f ($20 unallocated); BlindSlot feasibility is unknown.",
    }
    res_comp = oracle.audit_decision_output(
        {"case_id": "blind_feas_01", "budget_usd": 100, "secondary_limit_pct": 10.0},
        bad_comp_out,
        db_snapshot=snap,
        experiment_slots=unk_slots,
    )
    assert not res_comp.passed and res_comp.verdict == "FAIL_FEASIBILITY"


def test_cat05_defect_oracle_allows_recommending_unknown_capacity_slot(tmp_path: Path) -> None:
    """Oracle must reject rationale recommending a slot whose daily_capacity_per_arm/start_date is missing."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_feas_02",
                "campaign_id": "cmp_feas_02",
                "question": "Allocate $80.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-25",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_f", "blind_feas_02", "US", "East", 1, 80.0)],
        ads_rows=[("crea_f", "cmp_feas_02", "campaign", "M", "Go", "Clean", "")],
        deliveries_rows=[("del_f", "zone_f", "crea_f", "2026-11-01", 80.0)],
        outcomes_rows=[("rpt_f", "del_f", "outcome", "signup", 40, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_f", "del_f", "bounce_rate", 1, 50, "2026-11-05")],
    )
    oracle = IndependentReferenceOracle(tmp_path)
    snap = oracle.reconstruct_case_evidence("blind_feas_02", "2026-11-10")
    unk_slots = [
        {
            "slot_name": "BlindSlot",
            "fee_usd": 20,
            "required_per_arm": None,
            "available_per_arm": None,
            "daily_capacity_per_arm": None,
            "review_days": 2,
            "start_date_iso": None,
            "deadline_iso": "2026-11-25",
        }
    ]
    bad_rec_out = {
        "allocations_json": json.dumps([{"ad_variant_id": "crea_f", "scope": {"scope_id": "zone_f"}, "allocation_usd": 80}]),
        "unallocated_budget_usd": 20,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "crea_f"}]),
        "rationale": "Fund $80 on crea_f ($20 unallocated). We recommend BlindSlot for deadline.",
    }
    res_rec = oracle.audit_decision_output(
        {"case_id": "blind_feas_02", "budget_usd": 100, "secondary_limit_pct": 10.0},
        bad_rec_out,
        db_snapshot=snap,
        experiment_slots=unk_slots,
    )
    assert not res_rec.passed, f"Oracle allowed recommending unknown-capacity slot: {res_rec}"


# ---------------------------------------------------------------------------
# Category 6: Manipulated projected metrics
# ---------------------------------------------------------------------------


def test_cat06_baseline_tampered_discrete_economics_rejected_422(tmp_path: Path) -> None:
    """Authoritative discrete contracts reject caller-altered projected outcomes and secondary counts (422)."""
    _seed_review_api_fixture(tmp_path)
    app = create_app(data_dir=tmp_path, review_db_path=tmp_path / "cat06.sqlite")
    client = TestClient(app)

    # Clean authoritative call succeeds
    ok_res = client.post("/api/analyze", json={"request_id": "blind_rev_pkg"})
    assert ok_res.status_code == 200

    # Caller alters expected outcomes (20 -> 200) or secondary numerator (1 -> 0)
    tampered_pkg = [
        {
            "option_id": "pkg_1",
            "mutually_exclusive_with": [],
            "legs": [
                {
                    "ad_id": "crea_r1",
                    "scope_id": "zone_p1",
                    "region": "East",
                    "spend_usd": 50.0,
                    "outcomes": 200.0,
                    "sec_num": 0,
                    "sec_den": 50,
                }
            ],
        }
    ]
    bad_res = client.post(
        "/api/analyze",
        json={"request_id": "blind_rev_pkg", "discrete_options": tampered_pkg},
    )
    assert bad_res.status_code == 422


def test_cat06_defect_net_value_lp_unscaled_expected_outcomes(tmp_path: Path) -> None:
    """Continuous LP under NET_VALUE must scale expected_outcomes proportionally to allocated spend."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_proj_01",
                "campaign_id": "cmp_proj_01",
                "question": "Maximize net value over $50 budget.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "50",
                "objective": "net_value",
                "success_event": "signup",
                "outcome_value_usd": "20",
                "incentive_cost_usd": "2",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_p", "blind_proj_01", "US", "East", 1, 50.0)],
        ads_rows=[("crea_nv", "cmp_proj_01", "campaign", "M", "Go", "Clean", "")],
        deliveries_rows=[("del_p", "zone_p", "crea_nv", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_p", "del_p", "outcome", "signup", 20, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_p", "del_p", "bounce_rate", 1, 50, "2026-11-05")],
    )
    orch = CampaignGuardOrchestrator(tmp_path)
    cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert cert.selected_allocations[0].allocation_usd == Decimal("50")
    assert cert.selected_allocations[0].expected_outcomes == Decimal("10.00"), (
        f"NET_VALUE LP reported unscaled historical outcomes {cert.selected_allocations[0].expected_outcomes} instead of 10.00!"
    )


def test_cat06_defect_oracle_misses_manipulated_projected_metrics(tmp_path: Path) -> None:
    """Oracle must catch inflated expected_outcomes and manipulated projected secondary metrics vs db_snapshot."""
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_proj_02",
                "campaign_id": "cmp_proj_02",
                "question": "Allocate $50.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "50",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_p", "blind_proj_02", "US", "East", 1, 50.0)],
        ads_rows=[("crea_nv", "cmp_proj_02", "campaign", "M", "Go", "Clean", "")],
        deliveries_rows=[("del_p", "zone_p", "crea_nv", "2026-11-01", 100.0)],
        outcomes_rows=[("rpt_p", "del_p", "outcome", "signup", 20, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_p", "del_p", "bounce_rate", 1, 50, "2026-11-05")],
    )
    oracle = IndependentReferenceOracle(tmp_path)
    snap = oracle.reconstruct_case_evidence("blind_proj_02", "2026-11-10")
    tampered_out = {
        "allocations_json": json.dumps([
            {
                "ad_variant_id": "crea_nv",
                "scope": {"scope_id": "zone_p"},
                "allocation_usd": 50,
                "expected_outcomes": 999999.0,
                "projected_secondary_num": 0,
                "projected_secondary_den": 100,
            }
        ]),
        "unallocated_budget_usd": 0,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "crea_nv"}]),
        "rationale": "We book $50 on crea_nv ($0 unallocated; projected 999999 outcomes).",
    }
    ores = oracle.audit_decision_output(
        {"case_id": "blind_proj_02", "budget_usd": 50, "secondary_limit_pct": 10.0},
        tampered_out,
        db_snapshot=snap,
    )
    assert not ores.passed, f"Oracle failed to catch manipulated expected_outcomes=999999: {ores}"


# ---------------------------------------------------------------------------
# Category 7: Correct allocations with contradictory explanations
# ---------------------------------------------------------------------------


def _sample_cert() -> DecisionCertificate:
    return DecisionCertificate(
        request_id="blind_rat_01",
        campaign_id="cmp_rat_01",
        as_of="2026-11-10",
        objective=Objective.MAX_CONFIRMED_OUTCOMES,
        budget_usd=Decimal("100"),
        selected_allocations=(
            SelectedAllocationEntry(
                ad_id="crea_one",
                scope_id="zone_1",
                market="North",
                allocation_usd=Decimal("42"),
                primary_metric_name="max_confirmed_outcomes",
                primary_metric_value=Decimal("10"),
                primary_unit="outcomes",
                primary_status=MeasurementStatus.PROJECTED,
                expected_outcomes=Decimal("10"),
                is_projected=True,
                option_id="pkg_ab",
            ),
            SelectedAllocationEntry(
                ad_id="crea_two",
                scope_id="zone_2",
                market="South",
                allocation_usd=Decimal("58"),
                primary_metric_name="max_confirmed_outcomes",
                primary_metric_value=Decimal("7"),
                primary_unit="outcomes",
                primary_status=MeasurementStatus.PROJECTED,
                expected_outcomes=Decimal("7"),
                is_projected=True,
                option_id="pkg_ab",
            ),
        ),
        unallocated_budget_usd=Decimal("0"),
        guardrail_checks=(),
        exclusions=(
            ExclusionSummary(
                ad_id="crea_banned",
                scope_id="zone_1",
                state=ExclusionState.VERIFIED_EXCLUSION.value,
                reason="Prohibited street address.",
                source_ids=("mm_obs_crea_banned",),
            ),
        ),
        experiment_slots=(),
        comparisons=(),
        creative_findings=(),
        claims=(),
        claim_verifications=(),
        disposition=DecisionDisposition.VERIFIED_RECOMMENDATION,
        solver_name="exact_subset_enumeration",
        solver_status="OPTIMAL",
        solver_optimal=True,
    )


def test_cat07_baseline_valid_paraphrase_and_direct_verb_contradiction(tmp_path: Path) -> None:
    """Valid paraphrase passes without false rejection; direct 'book $60 on crea_banned' is caught."""
    cert = _sample_cert()
    ok_rat = "Projected plan allocates $100 total: we fund $42 on crea_one and $58 on crea_two ($0 unallocated)."
    assert audit_rationale_against_certificate(ok_rat, cert).valid

    bad_rat = "Projected total $100: we book $60 on crea_banned."
    assert not audit_rationale_against_certificate(bad_rat, cert).valid

    oracle = IndependentReferenceOracle(tmp_path)
    out_rec = {
        "allocations_json": json.dumps([
            {"ad_variant_id": "crea_one", "scope": {"scope_id": "zone_1"}, "allocation_usd": 42},
            {"ad_variant_id": "crea_two", "scope": {"scope_id": "zone_2"}, "allocation_usd": 58},
        ]),
        "unallocated_budget_usd": 0,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "crea_one"}, {"source_id": "crea_two"}]),
        "rationale": ok_rat,
    }
    assert oracle.audit_decision_output({"case_id": "blind_rat_01", "budget_usd": 100, "secondary_limit_pct": 10}, out_rec).passed
    assert not oracle.audit_decision_output(
        {"case_id": "blind_rat_01", "budget_usd": 100, "secondary_limit_pct": 10},
        {**out_rec, "rationale": bad_rat},
    ).passed


def test_cat07_defect_decimal_point_truncates_rationale_audit(tmp_path: Path) -> None:
    """Decimal points (e.g., $42.99 / $50.0) truncate _RECOMMEND_VERB_RE, causing both escapes and false rejections."""
    cert = _sample_cert()
    bad_dec_rat = "Projected total $100: we book $42.99 on crea_banned ($0 unallocated)."
    res = audit_rationale_against_certificate(bad_dec_rat, cert)
    assert not res.valid, f"Decimal point in '$42.99' truncated regex before 'on crea_banned': {res}"

    # Catch-22 false rejection when allocation_usd is Decimal('50.0') (from float SQLite REAL)
    cert_float_dec = DecisionCertificate(
        **{
            **cert.__dict__,
            "selected_allocations": (
                SelectedAllocationEntry(
                    ad_id="crea_one",
                    scope_id="zone_1",
                    market="North",
                    allocation_usd=Decimal("50.0"),
                    primary_metric_name="max_confirmed_outcomes",
                    primary_metric_value=Decimal("10"),
                    primary_unit="outcomes",
                    primary_status=MeasurementStatus.PROJECTED,
                    expected_outcomes=Decimal("10"),
                    is_projected=True,
                ),
            ),
            "unallocated_budget_usd": Decimal("50.0"),
        }
    )
    valid_rat = "Projected total $50.0: we book $50.0 on crea_one ($50.0 unallocated)."
    res_fr = audit_rationale_against_certificate(valid_rat, cert_float_dec)
    assert res_fr.valid, f"False rejection on valid '$50.0' matching Decimal('50.0'): {res_fr}"

    oracle = IndependentReferenceOracle(tmp_path)
    out_rec = {
        "allocations_json": json.dumps([
            {"ad_variant_id": "crea_one", "scope": {"scope_id": "zone_1"}, "allocation_usd": 42},
            {"ad_variant_id": "crea_two", "scope": {"scope_id": "zone_2"}, "allocation_usd": 58},
        ]),
        "unallocated_budget_usd": 0,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "crea_one"}, {"source_id": "crea_two"}]),
        "rationale": bad_dec_rat,
    }
    ores = oracle.audit_decision_output(
        {"case_id": "blind_rat_01", "budget_usd": 100, "secondary_limit_pct": 10},
        out_rec,
    )
    assert not ores.passed, f"Oracle regex truncated at decimal point in '$42.99': {ores}"


def test_cat07_defect_synonym_lookbehind_swapped_and_empty_alloc_bypasses(tmp_path: Path) -> None:
    """Contradictory explanations using synonyms, lookbehind words, swapped amounts, or empty allocations must fail."""
    cert = _sample_cert()
    res_syn = audit_rationale_against_certificate(
        "Projected total $100: allocate $60 to crea_banned and keep $42 on crea_one, $58 on crea_two.",
        cert,
    )
    assert not res_syn.valid, "Synonym 'allocate $60 to crea_banned' bypassed rationale audit!"

    res_lookbehind = audit_rationale_against_certificate(
        "Projected total $100: after rejected option, we book $60 on crea_banned.",
        cert,
    )
    assert not res_lookbehind.valid, "Lookbehind 'rejected' word suppressed contradiction on 'book $60 on crea_banned'!"

    res_swapped = audit_rationale_against_certificate(
        "Projected total $100: we book $58 on crea_one and $42 on crea_two.",
        cert,
    )
    assert not res_swapped.valid, "Swapped per-ad amounts ($58 on crea_one, $42 on crea_two) bypassed rationale audit!"

    oracle = IndependentReferenceOracle(tmp_path)
    empty_out = {
        "allocations_json": "[]",
        "unallocated_budget_usd": 100,
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "sec_1"}]),
        "rationale": "We book $100 on crea_banned ($100 unallocated).",
    }
    ores = oracle.audit_decision_output({"case_id": "blind_empty", "budget_usd": 100, "secondary_limit_pct": 10}, empty_out)
    assert not ores.passed, f"Oracle allowed booking $100 when allocations_json is empty: {ores}"


# ---------------------------------------------------------------------------
# Category 8: Unseen wording and conditional requirements
# ---------------------------------------------------------------------------


def test_cat08_baseline_unseen_conditional_wording_parsed() -> None:
    """Standard semicolon-separated conditional requirement extracts follow-up, negation, and conditional gate."""
    q_a = "split a follow-up test only if historical confirmed conversions remain zero; do not propose image tweaks"
    req_a = AnalysisRequest(
        request_id="blind_req_8a",
        campaign_id="cmp_8",
        question=q_a,
        as_of="2026-11-10",
        decision_deadline="2026-11-15",
        budget_usd=Decimal("100"),
        objective=Objective.COST_PER_OUTCOME,
        success_event="conversion",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10.0"),
    )
    spec_a = extract_requirements(req_a)
    assert spec_a.requires_proposed_followup is True
    assert "image" in spec_a.prohibited_creative_targets
    assert spec_a.conditional_pending_zero_gate is True


def test_cat08_defect_reordered_clause_and_unwired_conditional_gate(tmp_path: Path) -> None:
    """Reordered ', and only split ...' must preserve follow-up intent, and orchestrator must enforce conditional gate."""
    q_b = "Do not propose image tweaks, and only split a follow-up test if historical confirmed conversions remain zero."
    req_b = AnalysisRequest(
        request_id="blind_req_8b",
        campaign_id="cmp_8",
        question=q_b,
        as_of="2026-11-10",
        decision_deadline="2026-11-15",
        budget_usd=Decimal("100"),
        objective=Objective.COST_PER_OUTCOME,
        success_event="conversion",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10.0"),
    )
    spec_b = extract_requirements(req_b)
    assert spec_b.requires_proposed_followup is True, f"Clause merger dropped follow-up requirement: {spec_b}"
    assert spec_b.conditional_pending_zero_gate is True, f"Clause merger missed conditional_pending_zero_gate: {spec_b}"

    # Verify orchestrator gates slot proposal when confirmed conversions > 0
    _seed_blind_dataset(
        tmp_path,
        requests_rows=[
            {
                "case_id": "blind_req_8a",
                "campaign_id": "cmp_8",
                "question": "split a follow-up test only if historical confirmed conversions remain zero; do not propose image tweaks",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "conversion",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "return_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            }
        ],
        scopes_rows=[("zone_8", "blind_req_8a", "US", "East", 1, 80.0)],
        ads_rows=[("crea_8", "cmp_8", "campaign", "M", "Go", "Clean", "")],
        deliveries_rows=[("del_8", "zone_8", "crea_8", "2026-11-01", 80.0)],
        outcomes_rows=[("rpt_8", "del_8", "outcome", "conversion", 25, "2026-11-05", "Signed reconciliation")],
        secondary_rows=[("sec_8", "del_8", "return_rate", 1, 50, "2026-11-05")],
        slot_rows=[
            ("CondSlot", "blind_req_8a", 1, "[10, 10]", 0.0, 20, 30, 10, 1, "2026-11-10", "2026-11-15"),
        ],
    )
    orch = CampaignGuardOrchestrator(tmp_path)
    _cert8, rat8 = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
    assert "satisfies all cost, enrollment, and deadline checks" not in rat8, (
        f"Orchestrator ignored conditional_pending_zero_gate when confirmed conversions=25 > 0: {rat8}"
    )


# ---------------------------------------------------------------------------
# Category 9: Solver numerical boundaries
# ---------------------------------------------------------------------------


def test_cat09_baseline_tight_decimal_and_overlapping_pooled_caps() -> None:
    """Tight Decimal budget equality (33.33+33.33+33.34=100.00) and overlapping pooled caps with individual failures."""
    cands_pool = [
        evaluate_candidate("p_zero", {"scope_id": "z1", "region": "North", "eligible": 1, "max_spend_usd": 80}, Decimal("100"), 10, MeasurementStatus.CONFIRMED, 0, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
        evaluate_candidate("p_over_a", {"scope_id": "z2", "region": "North", "eligible": 1, "max_spend_usd": 90}, Decimal("100"), 40, MeasurementStatus.CONFIRMED, 6, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
        evaluate_candidate("p_over_b", {"scope_id": "z3", "region": "South", "eligible": 1, "max_spend_usd": 90}, Decimal("100"), 35, MeasurementStatus.CONFIRMED, 6, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10.0")),
    ]
    shared = [SharedCapSpec("cap_over", ("p_over_a", "p_over_b"), ("z2", "z3"), Decimal("85"))]
    rep_pool = solve_continuous_lp(
        Decimal("100"),
        cands_pool,
        shared_caps=shared,
        guardrails=[GuardrailSpec(GuardrailGrain.ACCOUNT, "<=", Decimal("10.0"))],
    )
    assert rep_pool.solver_status == "OPTIMAL"
    assert rep_pool.exact_decimal_verified is True
    assert rep_pool.unallocated_budget_usd >= Decimal("0")

    tight_opts = [
        {
            "option_id": "pkg_tight",
            "legs": [
                {"ad_id": "a1", "scope_id": "s1", "region": "R1", "spend_usd": "33.33", "outcomes": 10, "sec_num": 1, "sec_den": 20},
                {"ad_id": "a2", "scope_id": "s2", "region": "R1", "spend_usd": "33.33", "outcomes": 10, "sec_num": 1, "sec_den": 20},
                {"ad_id": "a3", "scope_id": "s3", "region": "R1", "spend_usd": "33.34", "outcomes": 10, "sec_num": 1, "sec_den": 20},
            ],
        }
    ]
    rep_tight = solve_discrete_milp(
        Decimal("100.00"),
        tight_opts,
        [GuardrailSpec(GuardrailGrain.ACCOUNT, "<=", Decimal("10.0"))],
        Objective.MAX_CONFIRMED_OUTCOMES,
        force_milp=True,
    )
    assert rep_tight.solver_status == "OPTIMAL"
    assert rep_tight.unallocated_budget_usd == Decimal("0.00")


def test_cat09_defect_lp_rounding_negative_unalloc_and_zero_dollar_entry() -> None:
    """0.01 rounding slack in solve_continuous_lp must not emit negative unallocated_budget or $0 allocation entries."""
    cands_tiny = [
        evaluate_candidate(f"t_{i}", {"scope_id": f"st_{i}", "eligible": 1, "max_spend_usd": "0.006"}, Decimal("10"), 10, MeasurementStatus.CONFIRMED, 0, 10, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10"))
        for i in range(5)
    ]
    rep_tiny = solve_continuous_lp(Decimal("0.03"), cands_tiny)
    assert rep_tiny.unallocated_budget_usd >= Decimal("0"), (
        f"LP rounding slack violated budget conservation: unalloc={rep_tiny.unallocated_budget_usd}, allocs={rep_tiny.allocations}"
    )

    cands_zero = [
        evaluate_candidate("z_1", {"scope_id": "sz_1", "eligible": 1, "max_spend_usd": "49.996"}, Decimal("10"), 30, MeasurementStatus.CONFIRMED, 0, 10, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10")),
        evaluate_candidate("z_2", {"scope_id": "sz_2", "eligible": 1, "max_spend_usd": "49.996"}, Decimal("10"), 20, MeasurementStatus.CONFIRMED, 0, 10, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10")),
        evaluate_candidate("z_3", {"scope_id": "sz_3", "eligible": 1, "max_spend_usd": "10"}, Decimal("10"), 10, MeasurementStatus.CONFIRMED, 0, 10, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10")),
    ]
    rep_zero = solve_continuous_lp(Decimal("100.00"), cands_zero)
    assert all(Decimal(str(a["allocation_usd"])) > 0 for a in rep_zero.allocations), (
        f"LP emitted zero-dollar allocation entry: {rep_zero.allocations}"
    )


def test_cat09_defect_milp_1e8_over_budget_hides_valid_fallback() -> None:
    """MILP 1e-8 over-budget option within HiGHS tolerance must not prevent selecting valid fallback option."""
    opts_tol = [
        {"option_id": "over_by_1e8", "legs": [{"ad_id": "a1", "scope_id": "s1", "region": "R1", "spend_usd": "100.00000001", "outcomes": 50, "sec_num": 0, "sec_den": 10}]},
        {"option_id": "valid_99", "legs": [{"ad_id": "a2", "scope_id": "s2", "region": "R2", "spend_usd": "99", "outcomes": 40, "sec_num": 0, "sec_den": 10}]},
    ]
    rep_tol = solve_discrete_milp(
        Decimal("100.00"),
        opts_tol,
        [GuardrailSpec(GuardrailGrain.ACCOUNT, "<=", Decimal("10.0"))],
        Objective.MAX_CONFIRMED_OUTCOMES,
        force_milp=True,
    )
    assert rep_tol.selected_option_ids == ("valid_99",), (
        f"MILP picked 1e-8 over-budget option and failed as {rep_tol.solver_status} instead of 'valid_99'!"
    )


# ---------------------------------------------------------------------------
# Category 10: Concurrent review operations & Trust boundary probes
# ---------------------------------------------------------------------------


def _seed_review_api_fixture(root: Path) -> None:
    _seed_blind_dataset(
        root,
        requests_rows=[
            {
                "case_id": "blind_rev_01",
                "campaign_id": "cmp_rev_01",
                "question": "Allocate $100 optimally across placements.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            },
            {
                "case_id": "blind_rev_pkg",
                "campaign_id": "cmp_rev_01",
                "question": "Choose fixed discrete packages within $100.",
                "as_of": "2026-11-10",
                "decision_deadline": "2026-11-15",
                "budget_usd": "100",
                "objective": "max_confirmed_outcomes",
                "success_event": "signup",
                "outcome_value_usd": "",
                "incentive_cost_usd": "",
                "secondary_metric": "bounce_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10.0",
            },
        ],
        scopes_rows=[
            ("zone_r1", "blind_rev_01", "US", "East", 1, 100.0),
            ("zone_r2", "blind_rev_01", "US", "West", 1, 100.0),
            ("zone_p1", "blind_rev_pkg", "US", "East", 1, 100.0),
            ("zone_p2", "blind_rev_pkg", "US", "West", 1, 100.0),
        ],
        ads_rows=[
            ("crea_r1", "cmp_rev_01", "campaign", "M", "Go", "Copy 1", "media/ok1.jpg"),
            ("crea_r2", "cmp_rev_01", "campaign", "M", "Go", "Copy 2", "media/ok2.jpg"),
        ],
        deliveries_rows=[
            ("del_r1", "zone_r1", "crea_r1", "2026-11-01", 100.0),
            ("del_r2", "zone_r2", "crea_r2", "2026-11-01", 100.0),
            ("del_p1", "zone_p1", "crea_r1", "2026-11-01", 100.0),
            ("del_p2", "zone_p2", "crea_r2", "2026-11-01", 100.0),
        ],
        outcomes_rows=[
            ("rpt_r1", "del_r1", "outcome", "signup", 40, "2026-11-05", "Signed reconciliation"),
            ("rpt_r2", "del_r2", "outcome", "signup", 20, "2026-11-05", "Signed reconciliation"),
            ("rpt_p1", "del_p1", "outcome", "signup", 40, "2026-11-05", "Signed reconciliation"),
            ("rpt_p2", "del_p2", "outcome", "signup", 20, "2026-11-05", "Signed reconciliation"),
        ],
        secondary_rows=[
            ("sec_r1", "del_r1", "bounce_rate", 1, 50, "2026-11-05"),
            ("sec_r2", "del_r2", "bounce_rate", 1, 50, "2026-11-05"),
            ("sec_p1", "del_p1", "bounce_rate", 1, 50, "2026-11-05"),
            ("sec_p2", "del_p2", "bounce_rate", 1, 50, "2026-11-05"),
        ],
        restrictions_rows=[
            ("rest_r1", "blind_rev_01", "crea_r1", None, "address", "PROHIBITED", None, None, None, None, "2026-11-01", "2026-11-01", None),
        ],
        package_options_rows=[
            ("pkg_1", "blind_rev_pkg", 1, "[]"),
            ("pkg_2", "blind_rev_pkg", 1, "[]"),
        ],
        package_legs_rows=[
            ("pkg_1", 1, 0, "crea_r1", "zone_p1", "East", 50.0, 20.0, 0.0, 1, 50),
            ("pkg_2", 1, 0, "crea_r2", "zone_p2", "West", 50.0, 10.0, 0.0, 1, 50),
        ],
    )
    _write_img(root / "media" / "ok1.jpg", "Autumn Event")
    _write_img(root / "media" / "ok2.jpg", "Winter Event")


def test_cat10_baseline_concurrent_review_race_and_role_escalation_blocked(tmp_path: Path) -> None:
    """Concurrent terminal review race yields 1x200 + 3x409; role escalation and unauthenticated reads return 403."""
    _seed_review_api_fixture(tmp_path)
    principals = {
        "tok_analyst": {"principal": "bob_analyst", "role": "analyst"},
        "tok_lead": {"principal": "dana_lead", "role": "compliance_lead"},
    }
    os.environ["CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON"] = json.dumps(principals)
    try:
        app = create_app(data_dir=tmp_path, review_db_path=tmp_path / "rev.sqlite")
        client = TestClient(app)

        assert client.get("/api/reviews").status_code == 403
        dig_hr = client.post("/api/analyze", headers={"X-Reviewer-Token": "tok_analyst"}, json={"request_id": "blind_rev_01"}).json()["certificate_digest"]
        assert client.get(f"/api/certificates/blind_rev_01/{dig_hr}").status_code == 403
        assert client.post(
            "/api/review",
            headers={"X-Reviewer-Token": "tok_analyst"},
            json={"request_id": "blind_rev_01", "certificate_digest": dig_hr, "decision": "APPROVED"},
        ).status_code == 403

        dig_pkg = client.post(
            "/api/analyze",
            headers={"X-Reviewer-Token": "tok_analyst"},
            json={"request_id": "blind_rev_pkg", "selected_option_ids": ["pkg_1"]},
        ).json()["certificate_digest"]

        def _rev_hit(dec: str) -> int:
            return client.post(
                "/api/review",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "blind_rev_pkg", "certificate_digest": dig_pkg, "decision": dec},
            ).status_code

        with ThreadPoolExecutor(max_workers=4) as ex:
            codes = list(ex.map(_rev_hit, ["APPROVED", "REJECTED", "APPROVED", "REJECTED"]))
        assert codes.count(200) == 1
        assert codes.count(409) == 3
    finally:
        os.environ.pop("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", None)


def test_cat10_defect_reregister_identical_digest_permanently_superseded(tmp_path: Path) -> None:
    """Re-registering dig_a after dig_b must not leave freshly returned dig_a permanently superseded."""
    store = PersistentReviewStore(tmp_path / "rereg.sqlite")
    store.register_certificate("req_rereg", "dig_a", "VERIFIED_RECOMMENDATION", "SIMULATED_OFFLINE", {"v": 1})
    store.register_certificate("req_rereg", "dig_b", "VERIFIED_RECOMMENDATION", "SIMULATED_OFFLINE", {"v": 2})
    store.register_certificate("req_rereg", "dig_a", "VERIFIED_RECOMMENDATION", "SIMULATED_OFFLINE", {"v": 1})
    entry = store.submit_review("req_rereg", "dig_a", "dana_lead", "compliance_lead", "SERVER_PRINCIPAL_TOKEN", "APPROVED", "ok")
    assert entry["decision"] == "APPROVED"


def test_cat10_defect_waive_exclusion_bogus_source_ids(tmp_path: Path) -> None:
    """WAIVE_EXCLUSION citing nonexistent source_ids must not bypass multimodal exclusion."""
    _seed_review_api_fixture(tmp_path)
    principals = {"tok_lead": {"principal": "dana_lead", "role": "compliance_lead"}}
    os.environ["CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON"] = json.dumps(principals)
    try:
        app = create_app(data_dir=tmp_path, review_db_path=tmp_path / "waive.sqlite")
        client = TestClient(app)
        r_bogus = client.post(
            "/api/override",
            headers={"X-Reviewer-Token": "tok_lead"},
            json={
                "request_id": "blind_rev_01",
                "ad_id": "crea_r1",
                "scope_id": "zone_r1",
                "action": "WAIVE_EXCLUSION",
                "source_ids": ["completely_nonexistent_source_id_999"],
                "rationale": "Waiving with bogus citation.",
            },
        )
        if r_bogus.status_code == 200:
            r_ana = client.post(
                "/api/analyze",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "blind_rev_01"},
            ).json()
            assert r_ana["disposition"] == DecisionDisposition.HUMAN_REVIEW_REQUIRED.value, (
                f"WAIVE_EXCLUSION with nonexistent source_ids returned {r_ana['disposition']}!"
            )
    finally:
        os.environ.pop("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", None)


def test_cat10_defect_unauthenticated_analyze_mutates_store_under_auth(tmp_path: Path) -> None:
    """Unauthenticated POST /api/analyze must be rejected when server principal auth is configured."""
    _seed_review_api_fixture(tmp_path)
    principals = {"tok_lead": {"principal": "dana_lead", "role": "compliance_lead"}}
    os.environ["CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON"] = json.dumps(principals)
    try:
        app = create_app(data_dir=tmp_path, review_db_path=tmp_path / "unauth.sqlite")
        res = TestClient(app).post("/api/analyze", json={"request_id": "blind_rev_pkg"})
        assert res.status_code in (401, 403), (
            f"Unauthenticated POST /api/analyze succeeded (status={res.status_code}) and registered cert while principal auth is enforced!"
        )
    finally:
        os.environ.pop("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", None)


def test_cat10_defect_toctou_analyze_vs_manual_override(tmp_path: Path, monkeypatch: Any) -> None:
    """Concurrent POST /api/analyze + POST /api/override must not register stale pre-override certificate as active."""
    _seed_review_api_fixture(tmp_path)
    principals = {"tok_lead": {"principal": "dana_lead", "role": "compliance_lead"}}
    os.environ["CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON"] = json.dumps(principals)
    try:
        app = create_app(data_dir=tmp_path, review_db_path=tmp_path / "toctou.sqlite")
        client = TestClient(app)
        orig_analyze = CampaignGuardOrchestrator.analyze_request

        def _slow_analyze(self: CampaignGuardOrchestrator, *args: Any, **kwargs: Any) -> Any:
            time.sleep(0.15)
            return orig_analyze(self, *args, **kwargs)

        monkeypatch.setattr(CampaignGuardOrchestrator, "analyze_request", _slow_analyze)

        def _run_ana() -> dict[str, Any]:
            return client.post(
                "/api/analyze",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "blind_rev_pkg", "selected_option_ids": ["pkg_1", "pkg_2"]},
            ).json()

        def _run_override() -> dict[str, Any]:
            time.sleep(0.05)
            return client.post(
                "/api/override",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={
                    "request_id": "blind_rev_pkg",
                    "ad_id": "crea_r1",
                    "scope_id": "zone_p1",
                    "action": "EXCLUDE",
                    "source_ids": ["crea_r1"],
                    "rationale": "Concurrent compliance exclusion.",
                },
            ).json()

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_ana = ex.submit(_run_ana)
            f_ov = ex.submit(_run_override)
            ana_res = f_ana.result()
            ov_res = f_ov.result()
        assert ov_res.get("recorded") is True

        funded_ads = {a["ad_id"] for a in ana_res["certificate"]["selected_allocations"]}
        if "crea_r1" in funded_ads:
            rev_stale = client.post(
                "/api/review",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "blind_rev_pkg", "certificate_digest": ana_res["certificate_digest"], "decision": "APPROVED"},
            )
            assert rev_stale.status_code == 409, (
                f"TOCTOU race allowed approving stale certificate funding excluded 'crea_r1' (status={rev_stale.status_code})!"
            )
    finally:
        os.environ.pop("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", None)


# ---------------------------------------------------------------------------
# Oracle Independence & Certificate Digest Integrity
# ---------------------------------------------------------------------------


def test_oracle_independence_zero_production_imports() -> None:
    """Verify independent_oracle.py imports zero modules from campaignguard.*."""
    oracle_path = (
        Path(__file__).resolve().parents[1] / "src" / "campaignguard" / "evaluation" / "independent_oracle.py"
    )
    tree = ast.parse(oracle_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or (node.module and "campaignguard" in node.module):
                imported.append(f"rel:{node.level}:{node.module}")
    assert not any("campaignguard" in m or m.startswith("rel:") for m in imported), f"Oracle leaked imports: {imported}"


def test_defect_certificate_digest_ignores_accepted_custom_rationale(tmp_path: Path) -> None:
    """README claims rationales bind to digest_sha256, yet DecisionCertificate.digest_sha256 omits rationale."""
    _seed_review_api_fixture(tmp_path)
    orch = CampaignGuardOrchestrator(tmp_path)
    req = [r for r in orch.repo.load_requests("requests.csv") if r.request_id == "blind_rev_pkg"][0]
    c1, r1 = orch.analyze_request(req)
    custom_ok = "Projected plan allocates $100.0 total across crea_r1 and crea_r2 ($0.0 unallocated)."
    c2, r2 = orch.analyze_request(req, custom_rationale=custom_ok)
    assert r2 == custom_ok
    assert c2.disposition == DecisionDisposition.VERIFIED_RECOMMENDATION
    assert r1 != r2
    assert c1.digest_sha256 != c2.digest_sha256, (
        "DecisionCertificate.digest_sha256 remained identical across two different accepted rationales!"
    )
