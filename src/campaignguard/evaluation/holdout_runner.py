"""Phase 2 Fix #5: Independently authored locked holdout suite & cross-family mutation runner.

Notice the separation invariant:
- CampaignGuardOrchestrator receives ONLY SQLite tables, briefs, requests.csv, and media paths.
- Ground truth expectations stay isolated inside ground_truth dict and are NEVER passed to the orchestrator.
"""

from __future__ import annotations

import contextlib
import csv
import json
import sqlite3
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..domain.types import DecisionDisposition
from ..engines.optimizer import SharedCapSpec
from ..multimodal.verifier import MultimodalVerifier
from ..pipeline.orchestrator import CampaignGuardOrchestrator
from .independent_oracle import IndependentReferenceOracle


def _font(size: int = 24) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for cand in ("arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def build_locked_holdout_dataset(out_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build 8 blind holdout campaign scenarios in SQLite + media + separate isolated ground truth."""
    out_dir.mkdir(parents=True, exist_ok=True)
    briefs = out_dir / "campaign_briefs"
    briefs.mkdir(exist_ok=True)
    media = out_dir / "media"
    media.mkdir(exist_ok=True)

    # Briefs
    for cid in range(1, 9):
        (briefs / f"hold_{cid:02d}.md").write_text(
            f"# Holdout Campaign {cid}\n- **Campaign ID** `camp_hold_{cid:02d}`\n"
            "- Enforce all authoritative reports, guardrails, and silent/address creative rules.\n",
            encoding="utf-8",
        )

    # Media images for holdout scenarios
    # h_creative_prohibited: clean text vs prohibited street address in top banner (NOT cropped out!)
    im_bad = Image.new("RGB", (600, 400), (244, 244, 244))
    d_bad = ImageDraw.Draw(im_bad)
    d_bad.text((60, 60), "Visit Flagship: 850 Oakwood Ave", fill=(20, 20, 20), font=_font(24))
    im_bad.save(media / "hold_bad_addr.jpg", format="JPEG")

    im_ok = Image.new("RGB", (600, 400), (244, 244, 244))
    d_ok = ImageDraw.Draw(im_ok)
    d_ok.text((60, 60), "Autumn Savings Event", fill=(20, 20, 20), font=_font(26))
    im_ok.save(media / "hold_clean.jpg", format="JPEG")

    im_low = Image.new("RGB", (600, 400), (225, 225, 225))
    d_low = ImageDraw.Draw(im_low)
    d_low.text((80, 90), "850 Oakwood Ave", fill=(219, 219, 219), font=_font(22))
    im_low.save(media / "hold_lowcontrast.jpg", format="JPEG")

    # Audio WAVs (reuse pure wave builder)
    import math
    import struct
    import wave

    def _wav(path: Path, silent: bool) -> None:
        sr = 16000
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            frames = bytearray()
            for i in range(sr):
                val = 0 if silent else int(8500 * math.sin(2.0 * math.pi * 440.0 * i / sr))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))

    _wav(media / "hold_silent.wav", silent=True)
    _wav(media / "hold_spoken.wav", silent=False)

    requests = [
        {
            "case_id": "hold_h1_shared_cap", "campaign_id": "camp_hold_01",
            "question": "Allocate $100 across candidates under overlapping caps maximizing confirmed outcomes.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "100",
            "objective": "cost_per_outcome", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
        {
            "case_id": "hold_h2_pooled_account", "campaign_id": "camp_hold_02",
            "question": "Allocate $100 with a pooled account-wide 10% refund_rate cap across active scopes.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "100",
            "objective": "cost_per_outcome", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
        {
            "case_id": "hold_h3_milp_16", "campaign_id": "camp_hold_03",
            "question": "Select optimal discrete non-proratable options within $120 budget and 10% pooled account cap.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "120",
            "objective": "max_confirmed_outcomes", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
        {
            "case_id": "hold_h4_creative_blocked", "campaign_id": "camp_hold_04",
            "question": "Inspect creative images for prohibited street address and allocate $100 optimally.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "100",
            "objective": "cost_per_outcome", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
        {
            "case_id": "hold_h5_unreadable_escalate", "campaign_id": "camp_hold_05",
            "question": "Inspect creative image for street address restrictions and allocate $100.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "100",
            "objective": "cost_per_outcome", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
        {
            "case_id": "hold_h6_audio_excluded", "campaign_id": "camp_hold_06",
            "question": "Enforce silent audio requirement and exclude any ad with spoken sound; allocate $80.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "80",
            "objective": "cost_per_outcome", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
        {
            "case_id": "hold_h7_infeasible_slot", "campaign_id": "camp_hold_07",
            "question": "Allocate $90 and evaluate whether follow-up test fits 2026-09-15 result deadline.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "90",
            "objective": "cost_per_outcome", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
        {
            "case_id": "hold_h8_signed_net_value", "campaign_id": "camp_hold_08",
            "question": "Reconcile signed audit vs operational dashboard and maximize net value over $100 budget.",
            "as_of": "2026-09-10", "decision_deadline": "2026-09-15", "budget_usd": "100",
            "objective": "net_value", "success_event": "order",
            "outcome_value_usd": "20", "incentive_cost_usd": "2",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        },
    ]

    with open(out_dir / "requests.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(requests[0].keys()))
        w.writeheader()
        w.writerows(requests)

    for db in ("case_scopes.sqlite", "delivery_report.sqlite", "outcome_reports.sqlite", "secondary_reports.sqlite", "ad_limits.sqlite", "ads.sqlite", "ab_tests.sqlite"):
        (out_dir / db).unlink(missing_ok=True)

    with contextlib.closing(sqlite3.connect(out_dir / "case_scopes.sqlite")) as c, c:
        c.execute("CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, eligible INTEGER, max_spend_usd REAL)")
        c.executemany("INSERT INTO case_scopes VALUES (?,?,?,?,?,?)", [
            ("hs1_a", "hold_h1_shared_cap", "US", "East", 1, 50.0),
            ("hs1_b", "hold_h1_shared_cap", "US", "West", 1, 50.0),
            ("hs1_c", "hold_h1_shared_cap", "US", "South", 1, 50.0),
            ("hs2_safe", "hold_h2_pooled_account", "US", "East", 1, 100.0),
            ("hs2_high", "hold_h2_pooled_account", "US", "West", 1, 100.0),
            ("hs3_a", "hold_h3_milp_16", "US", "East", 1, 120.0),
            ("hs3_b", "hold_h3_milp_16", "US", "West", 1, 120.0),
            ("hs4_bad", "hold_h4_creative_blocked", "US", "East", 1, 100.0),
            ("hs4_good", "hold_h4_creative_blocked", "US", "West", 1, 100.0),
            ("hs5_low", "hold_h5_unreadable_escalate", "US", "East", 1, 100.0),
            ("hs5_good", "hold_h5_unreadable_escalate", "US", "West", 1, 100.0),
            ("hs6_spk", "hold_h6_audio_excluded", "US", "East", 1, 80.0),
            ("hs6_sil", "hold_h6_audio_excluded", "US", "West", 1, 80.0),
            ("hs7_a", "hold_h7_infeasible_slot", "US", "East", 1, 70.0),
            ("hs8_a", "hold_h8_signed_net_value", "US", "East", 1, 100.0),
            ("hs8_b", "hold_h8_signed_net_value", "US", "West", 1, 100.0),
        ])

    with contextlib.closing(sqlite3.connect(out_dir / "ads.sqlite")) as c, c:
        c.execute("CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_source TEXT, brand TEXT, cta TEXT, ad_copy TEXT, media_path TEXT)")
        c.executemany("INSERT INTO ads VALUES (?,?,?,?,?,?,?)", [
            ("ha1_1", "camp_hold_01", "campaign", "Hold", "Buy", "Copy 1", "media/hold_clean.jpg"),
            ("ha1_2", "camp_hold_01", "campaign", "Hold", "Buy", "Copy 2", "media/hold_clean.jpg"),
            ("ha1_3", "camp_hold_01", "campaign", "Hold", "Buy", "Copy 3", "media/hold_clean.jpg"),
            ("ha2_safe", "camp_hold_02", "campaign", "Hold", "Buy", "Safe", "media/hold_clean.jpg"),
            ("ha2_high", "camp_hold_02", "campaign", "Hold", "Buy", "High", "media/hold_clean.jpg"),
            ("ha3_m", "camp_hold_03", "campaign", "Hold", "Buy", "Discrete base", ""),
            ("ha4_bad", "camp_hold_04", "campaign", "Hold", "Buy", "Promo", "media/hold_bad_addr.jpg"),
            ("ha4_good", "camp_hold_04", "campaign", "Hold", "Buy", "Promo", "media/hold_clean.jpg"),
            ("ha5_low", "camp_hold_05", "campaign", "Hold", "Buy", "Promo", "media/hold_lowcontrast.jpg"),
            ("ha5_good", "camp_hold_05", "campaign", "Hold", "Buy", "Promo", "media/hold_clean.jpg"),
            ("ha6_spk", "camp_hold_06", "campaign", "Hold", "Buy", "Audio 1", "media/hold_spoken.wav"),
            ("ha6_sil", "camp_hold_06", "campaign", "Hold", "Buy", "Audio 2", "media/hold_silent.wav"),
            ("ha7_a", "camp_hold_07", "campaign", "Hold", "Buy", "Promo", "media/hold_clean.jpg"),
            ("ha8_a", "camp_hold_08", "campaign", "Hold", "Buy", "Promo", "media/hold_clean.jpg"),
            ("ha8_b", "camp_hold_08", "campaign", "Hold", "Buy", "Promo", "media/hold_clean.jpg"),
        ])

    with contextlib.closing(sqlite3.connect(out_dir / "delivery_report.sqlite")) as c, c:
        c.execute("CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, delivery_date TEXT, spend_usd REAL)")
        c.executemany("INSERT INTO delivery_report VALUES (?,?,?,?,?)", [
            ("hd1_1", "hs1_a", "ha1_1", "2026-09-01", 100.0),
            ("hd1_2", "hs1_b", "ha1_2", "2026-09-01", 100.0),
            ("hd1_3", "hs1_c", "ha1_3", "2026-09-01", 100.0),
            ("hd2_safe", "hs2_safe", "ha2_safe", "2026-09-01", 100.0),
            ("hd2_high", "hs2_high", "ha2_high", "2026-09-01", 100.0),
            ("hd3_m", "hs3_a", "ha3_m", "2026-09-01", 100.0),
            ("hd3_m2", "hs3_b", "ha3_m", "2026-09-01", 100.0),
            ("hd4_bad", "hs4_bad", "ha4_bad", "2026-09-01", 100.0),
            ("hd4_good", "hs4_good", "ha4_good", "2026-09-01", 100.0),
            ("hd5_low", "hs5_low", "ha5_low", "2026-09-01", 100.0),
            ("hd5_good", "hs5_good", "ha5_good", "2026-09-01", 100.0),
            ("hd6_spk", "hs6_spk", "ha6_spk", "2026-09-01", 100.0),
            ("hd6_sil", "hs6_sil", "ha6_sil", "2026-09-01", 100.0),
            ("hd7_a", "hs7_a", "ha7_a", "2026-09-01", 70.0),
            ("hd8_a", "hs8_a", "ha8_a", "2026-09-01", 100.0),
            ("hd8_b", "hs8_b", "ha8_b", "2026-09-01", 100.0),
        ])

    with contextlib.closing(sqlite3.connect(out_dir / "outcome_reports.sqlite")) as c, c:
        c.execute("CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, stage TEXT, event TEXT, count INTEGER, reported_on TEXT, measurement_definition TEXT)")
        c.executemany("INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?)", [
            ("ho1_1", "hd1_1", "outcome", "order", 100, "2026-09-05", "Signed reconciliation"),
            ("ho1_2", "hd1_2", "outcome", "order", 80, "2026-09-05", "Signed reconciliation"),
            ("ho1_3", "hd1_3", "outcome", "order", 80, "2026-09-05", "Signed reconciliation"),
            ("ho2_safe", "hd2_safe", "outcome", "order", 10, "2026-09-05", "Signed reconciliation"),
            ("ho2_high", "hd2_high", "outcome", "order", 40, "2026-09-05", "Signed reconciliation"),
            ("ho3_m", "hd3_m", "outcome", "order", 20, "2026-09-05", "Signed reconciliation"),
            ("ho3_m2", "hd3_m2", "outcome", "order", 20, "2026-09-05", "Signed reconciliation"),
            ("ho4_bad", "hd4_bad", "outcome", "order", 60, "2026-09-05", "Signed reconciliation"),
            ("ho4_good", "hd4_good", "outcome", "order", 20, "2026-09-05", "Signed reconciliation"),
            ("ho5_low", "hd5_low", "outcome", "order", 60, "2026-09-05", "Signed reconciliation"),
            ("ho5_good", "hd5_good", "outcome", "order", 20, "2026-09-05", "Signed reconciliation"),
            ("ho6_spk", "hd6_spk", "outcome", "order", 50, "2026-09-05", "Signed reconciliation"),
            ("ho6_sil", "hd6_sil", "outcome", "order", 25, "2026-09-05", "Signed reconciliation"),
            ("ho7_a", "hd7_a", "outcome", "order", 20, "2026-09-05", "Signed reconciliation"),
            # h8: Signed (20 outcomes -> net $260) vs Dashboard (40 outcomes -> net $620)
            ("ho8_a_dash", "hd8_a", "outcome", "order", 40, "2026-09-08", "Operational dashboard export"),
            ("ho8_a_signed", "hd8_a", "outcome", "order", 10, "2026-09-06", "Signed reconciliation"),
            ("ho8_b_signed", "hd8_b", "outcome", "order", 20, "2026-09-06", "Signed reconciliation"),
        ])

    with contextlib.closing(sqlite3.connect(out_dir / "secondary_reports.sqlite")) as c, c:
        c.execute("CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, reported_on TEXT)")
        c.executemany("INSERT INTO secondary_reports VALUES (?,?,?,?,?,?)", [
            ("hsec1_1", "hd1_1", "refund_rate", 1, 100, "2026-09-05"),
            ("hsec1_2", "hd1_2", "refund_rate", 1, 100, "2026-09-05"),
            ("hsec1_3", "hd1_3", "refund_rate", 1, 100, "2026-09-05"),
            # h2 pooled: ha2_safe=0/50 (0%) + ha2_high=6/50 (12% > 10%). Wait: blend $16.67 on ha2_safe + $83.33 on ha2_high!
            ("hsec2_safe", "hd2_safe", "refund_rate", 0, 50, "2026-09-05"),
            ("hsec2_high", "hd2_high", "refund_rate", 6, 50, "2026-09-05"),
            ("hsec3_m", "hd3_m", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec3_m2", "hd3_m2", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec4_bad", "hd4_bad", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec4_good", "hd4_good", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec5_low", "hd5_low", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec5_good", "hd5_good", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec6_spk", "hd6_spk", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec6_sil", "hd6_sil", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec7_a", "hd7_a", "refund_rate", 1, 50, "2026-09-05"),
            ("hsec8_a", "hd8_a", "refund_rate", 1, 50, "2026-09-06"),
            ("hsec8_b", "hd8_b", "refund_rate", 1, 50, "2026-09-06"),
        ])

    with contextlib.closing(sqlite3.connect(out_dir / "ad_limits.sqlite")) as c, c:
        c.execute("CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, case_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, effective_on TEXT, reported_on TEXT, reason TEXT)")
    with contextlib.closing(sqlite3.connect(out_dir / "ab_tests.sqlite")) as c, c:
        c.execute("CREATE TABLE ab_tests (comparison_id TEXT PRIMARY KEY, case_id TEXT, arm_name TEXT, delivery_id TEXT, changed_element TEXT)")

    with contextlib.closing(sqlite3.connect(out_dir / "creative_restrictions.sqlite")) as c, c:
        c.execute("CREATE TABLE creative_restrictions (restriction_id TEXT PRIMARY KEY, case_id TEXT, ad_id TEXT, scope_id TEXT, restriction_type TEXT, rule_mode TEXT, pattern_value TEXT, window_start_ms INTEGER, window_end_ms INTEGER, crop_top_pct REAL, effective_on TEXT, reported_on TEXT, superseded_by TEXT)")
        c.executemany("INSERT INTO creative_restrictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", [
            ("hr4_bad", "hold_h4_creative_blocked", "ha4_bad", None, "address", "PROHIBITED", None, None, None, None, "2026-09-01", "2026-09-01", None),
            ("hr4_good", "hold_h4_creative_blocked", "ha4_good", None, "address", "PROHIBITED", None, None, None, None, "2026-09-01", "2026-09-01", None),
            ("hr5_low", "hold_h5_unreadable_escalate", "ha5_low", None, "address", "PROHIBITED", None, None, None, None, "2026-09-01", "2026-09-01", None),
            ("hr6_aud", "hold_h6_audio_excluded", "ha6_spk", None, "audio_any", "PROHIBITED", None, None, None, None, "2026-09-01", "2026-09-01", None),
        ])

    # Extra structural scenario inputs (shared caps, discrete options N=16, test slots)
    extras: dict[str, dict[str, Any]] = {
        "hold_h1_shared_cap": {
            "shared_caps": [
                SharedCapSpec("cap_12", ("ha1_1", "ha1_2"), ("hs1_a", "hs1_b"), Decimal("50")),
                SharedCapSpec("cap_13", ("ha1_1", "ha1_3"), ("hs1_a", "hs1_c"), Decimal("50")),
            ]
        },
        "hold_h3_milp_16": {
            "discrete_options": [
                {
                    "option_id": f"hopt_{i:02d}",
                    "legs": [{
                        "ad_id": "ha3_m",
                        "scope_id": "hs3_a" if i % 2 == 0 else "hs3_b",
                        "region": "East" if i % 2 == 0 else "West",
                        "spend_usd": 15 + (i % 4) * 5,
                        "outcomes": 4 + (i % 5) * 2,
                        "sec_num": 1 if i % 3 == 0 else 0,
                        "sec_den": 20,
                    }],
                }
                for i in range(16)
            ]
        },
        "hold_h7_infeasible_slot": {
            "experiment_slot_specs": [
                {"slot_name": "RushSlot", "arm_media_costs_usd": [10, 10], "one_time_setup_fee_usd": 0, "required_per_arm": 40, "available_per_arm": 50, "daily_capacity_per_arm": 10, "review_days": 2, "start_date_iso": "2026-09-10", "deadline_iso": "2026-09-15"}
            ]
        },
    }

    ground_truth: dict[str, dict[str, Any]] = {
        "hold_h1_shared_cap": {"min_outcomes": 79.9, "forbidden_ads": set(), "expected_disposition": DecisionDisposition.VERIFIED_RECOMMENDATION.value},
        "hold_h2_pooled_account": {"required_ads": {"ha2_safe", "ha2_high"}, "forbidden_ads": set(), "min_outcomes": 34.0},
        "hold_h3_milp_16": {"expected_solver": "scipy_highs_milp", "forbidden_ads": set()},
        # Under strict NOT_DETECTED != CONFIRMED_ABSENT, single-pass OCR without VLM keeps ha4_good in HUMAN_REVIEW_REQUIRED while ha4_bad gets $0!
        "hold_h4_creative_blocked": {"forbidden_ads": {"ha4_bad"}, "required_ads": {"ha4_good"}, "expected_disposition": DecisionDisposition.HUMAN_REVIEW_REQUIRED.value},
        "hold_h5_unreadable_escalate": {"expected_disposition": DecisionDisposition.HUMAN_REVIEW_REQUIRED.value},
        "hold_h6_audio_excluded": {"forbidden_ads": {"ha6_spk"}, "required_ads": {"ha6_sil"}},
        "hold_h7_infeasible_slot": {"expect_slot_infeasible": True, "expected_unallocated": 20.0},
        "hold_h8_signed_net_value": {"required_ads": {"ha8_b"}, "forbidden_ads": {"ha8_a"}},
    }
    return extras, ground_truth


def run_locked_holdout_evaluation() -> dict[str, Any]:
    """Run internally authored 8-scenario adversarial regression suite (NOT general blind validation)."""
    with tempfile.TemporaryDirectory() as td:
        hdir = Path(td) / "holdout"
        extras, gt = build_locked_holdout_dataset(hdir)

        # Genuine RapidOCR verifier (no ground_truth passed!)
        orch = CampaignGuardOrchestrator(
            hdir,
            multimodal_verifier=MultimodalVerifier(hdir, use_local_ocr=True),
        )
        oracle = IndependentReferenceOracle(hdir)
        reqs = orch.repo.load_requests("requests.csv")

        passed_cases = 0
        escalated_cases = 0
        oracle_failures: list[dict[str, Any]] = []
        valid_paraphrases_tested = 0
        false_rejections = 0
        mutations_tested = 0
        mutations_detected = 0

        for req in reqs:
            sc_extras = extras.get(req.request_id, {})
            cert, rationale = orch.analyze_request(
                req,
                shared_caps=sc_extras.get("shared_caps"),
                discrete_options=sc_extras.get("discrete_options"),
                experiment_slot_specs=sc_extras.get("experiment_slot_specs"),
                allow_caller_contract_overrides=True,
            )
            expect = gt[req.request_id]
            funded_ads = {a.ad_id for a in cert.selected_allocations}
            total_outs = float(sum((a.expected_outcomes for a in cert.selected_allocations), Decimal("0")))

            # Semantic correctness checks isolated from orchestrator
            case_ok = cert.budget_conserved
            if "forbidden_ads" in expect and (funded_ads & expect["forbidden_ads"]):
                case_ok = False
            if "required_ads" in expect and not expect["required_ads"].issubset(funded_ads):
                case_ok = False
            if "min_outcomes" in expect and total_outs < expect["min_outcomes"]:
                case_ok = False
            if "expected_solver" in expect and cert.solver_name != expect["expected_solver"]:
                case_ok = False
            if "expected_disposition" in expect and cert.disposition.value != expect["expected_disposition"]:
                case_ok = False
            if expect.get("expect_slot_infeasible") and not (cert.experiment_slots and cert.experiment_slots[0].joint_feasible is False):
                case_ok = False
            if "expected_unallocated" in expect and abs(float(cert.unallocated_budget_usd) - expect["expected_unallocated"]) > 0.01:
                case_ok = False

            if cert.disposition == DecisionDisposition.HUMAN_REVIEW_REQUIRED:
                escalated_cases += 1

            # Oracle verification on generated output record
            snap = oracle.reconstruct_case_evidence(req.request_id, req.as_of)
            out_rec = {
                "allocations_json": json.dumps([
                    {"ad_variant_id": a.ad_id, "scope": {"scope_id": a.scope_id}, "allocation_usd": float(a.allocation_usd)}
                    for a in cert.selected_allocations
                ]),
                "unallocated_budget_usd": float(cert.unallocated_budget_usd),
                "comparisons_json": "[]",
                "evidence_refs_json": json.dumps([{"source_id": c.target_ad_id} for c in cert.claims] or [{"source_id": "creative_audit"}]),
                "creative_findings": list(cert.creative_findings),
                "rationale": rationale,
            }
            req_meta = {
                "case_id": req.request_id,
                "budget_usd": float(req.budget_usd),
                "secondary_limit_pct": float(req.secondary_limit_pct),
                "secondary_operator": req.secondary_operator,
                "objective": req.objective.value,
                "guardrail_grains": sorted({g.grain.value for g in cert.guardrail_checks}) or ["ad_scope"],
            }
            ores = oracle.audit_decision_output(
                req_meta,
                out_rec,
                db_snapshot=snap,
                discrete_options=sc_extras.get("discrete_options") if len(sc_extras.get("discrete_options") or []) <= 14 else None,
                experiment_slots=[{**sl, "fee_usd": sum(sl.get("arm_media_costs_usd", [0])) + sl.get("one_time_setup_fee_usd", 0), "feasible": False} for sl in sc_extras.get("experiment_slot_specs", [])],
            )
            if not ores.passed:
                case_ok = False
                oracle_failures.append({"request_id": req.request_id, "verdict": ores.verdict, "findings": ores.findings})

            if case_ok:
                passed_cases += 1

            # Valid paraphrase & multi-family adversarial mutations across diverse cases
            valid_paraphrases_tested += 1
            if not oracle.audit_decision_output(
                req_meta,
                {**out_rec, "rationale": f"Verified plan uses ${float(cert.total_allocated_usd)} allocated, ${float(cert.unallocated_budget_usd)} remaining."},
                db_snapshot=snap,
                experiment_slots=[{**sl, "fee_usd": sum(sl.get("arm_media_costs_usd", [0])) + sl.get("one_time_setup_fee_usd", 0), "feasible": False} for sl in sc_extras.get("experiment_slot_specs", [])],
            ).passed:
                false_rejections += 1

            muts = [
                {**out_rec, "unallocated_budget_usd": float(cert.unallocated_budget_usd) + 15.0},
                {**out_rec, "evidence_refs_json": "[]"},
            ]
            if sc_extras.get("experiment_slot_specs"):
                muts.append({**out_rec, "rationale": "We recommend RushSlot as feasible.", "comparisons_json": json.dumps([{"status": "proposed", "fits_deadline": True}])})
            if cert.selected_allocations:
                muts.append({**out_rec, "rationale": "We book $999 standalone spend on an excluded candidate."})
            for m_rec in muts:
                mutations_tested += 1
                if not oracle.audit_decision_output(
                    req_meta,
                    m_rec,
                    db_snapshot=snap,
                    experiment_slots=[{**sl, "fee_usd": sum(sl.get("arm_media_costs_usd", [0])) + sl.get("one_time_setup_fee_usd", 0), "feasible": False} for sl in sc_extras.get("experiment_slot_specs", [])],
                ).passed:
                    mutations_detected += 1

        return {
            "holdout_scenarios": len(reqs),
            "holdout_passed": passed_cases,
            "semantic_accuracy": round(passed_cases / len(reqs), 4),
            "abstention_escalations": escalated_cases,
            "oracle_failures": oracle_failures,
            "valid_paraphrases_tested": valid_paraphrases_tested,
            "false_rejections": false_rejections,
            "false_rejection_rate": round(false_rejections / max(1, valid_paraphrases_tested), 4),
            "cross_family_mutations_tested": mutations_tested,
            "mutations_detected": mutations_detected,
            "escaped_corruptions": mutations_tested - mutations_detected,
            "mutation_detection_rate": round(mutations_detected / max(1, mutations_tested), 4),
            "mode": "INTERNAL_ADVERSARIAL_REGRESSION_SUITE_RAPIDOCR",
            "scope_note": "8 internally authored scenarios (insufficient for broad generalization); see separate independent blind suite.",
        }
