"""Build a 100% original, legally publishable synthetic demo dataset & media assets for CampaignGuard AI."""

from __future__ import annotations

import contextlib
import csv
import json
import math
import sqlite3
import struct
import wave
from pathlib import Path

from PIL import Image, ImageDraw


def _make_jpeg(path: Path, header_text: str, footer_text: str = "", low_contrast: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bg = (240, 240, 240) if not low_contrast else (225, 225, 225)
    fg = (25, 35, 55) if not low_contrast else (218, 218, 218)
    img = Image.new("RGB", (600, 400), color=bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(30, 30), (570, 260)], outline=fg, width=3)
    draw.text((60, 80), header_text, fill=fg)
    if footer_text:
        # Place footer in bottom 15% banner (removed cleanly by top-80% crop)
        draw.rectangle([(0, 340), (600, 400)], fill=(230, 220, 220))
        draw.text((40, 360), footer_text, fill=(140, 20, 20))
    img.save(path, format="JPEG", quality=92)


def _make_wav(path: Path, silent: bool = False, duration_sec: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    n = int(sr * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = 0 if silent else int(9000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def build_demo_dataset(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    briefs_dir = out_dir / "campaign_briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic campaign briefs (fictional brands: CloudLedger, TrailVolt, CafeNova)
    (briefs_dir / "camp_demo_01.md").write_text(
        "# CloudLedger — Finance Demo Series\n- **Campaign ID** `camp_demo_01`\n"
        "- Primary metric: Cost per attended qualified demo\n- Guardrail: no_show_rate <= 15.0%\n",
        encoding="utf-8",
    )
    (briefs_dir / "camp_demo_02.md").write_text(
        "# TrailVolt — Smart Commuter Pass\n- **Campaign ID** `camp_demo_02`\n"
        "- Primary metric: Max confirmed orders within multi-grain secondary limits\n",
        encoding="utf-8",
    )
    (briefs_dir / "camp_demo_03.md").write_text(
        "# CafeNova — Storefront Pickup Launch\n- **Campaign ID** `camp_demo_03`\n"
        "- Primary metric: Cost per fulfilled pickup order\n",
        encoding="utf-8",
    )

    # Generate clean synthetic media assets
    _make_jpeg(media_dir / "cloudledger_clean.jpg", "CloudLedger AI Expense Audit", "")
    _make_jpeg(media_dir / "cafenova_footer.jpg", "CafeNova Cold Brew", "Visit Wrong Addr: 99 Old Lane")
    _make_jpeg(media_dir / "cafenova_lowcontrast.jpg", "Unreadable Low Contrast Text", "", low_contrast=True)
    _make_wav(media_dir / "trailvolt_silent.wav", silent=True)
    _make_wav(media_dir / "trailvolt_spoken.wav", silent=False)

    # Write synthetic CSV requests covering key archetypes
    requests = [
        {
            "case_id": "demo_authority_conflict",
            "campaign_id": "camp_demo_01",
            "question": "Reconcile the signed 7-day report against the newer dashboard export and allocate $150 optimally.",
            "as_of": "2026-06-15",
            "decision_deadline": "2026-06-18",
            "budget_usd": "150",
            "objective": "cost_per_outcome",
            "success_event": "qualified_demo",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "no_show_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "15.0",
        },
        {
            "case_id": "demo_discrete_guardrail",
            "campaign_id": "camp_demo_02",
            "question": "Choose among fixed non-proratable packages with $120 budget and also a 12% cap in every funded market.",
            "as_of": "2026-06-15",
            "decision_deadline": "2026-06-18",
            "budget_usd": "120",
            "objective": "max_confirmed_outcomes",
            "success_event": "confirmed_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "refund_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "12.0",
        },
        {
            "case_id": "demo_crop_and_infeasible_test",
            "campaign_id": "camp_demo_03",
            "question": "Check creative using top 80% crop. Allocate $140 rollout and evaluate test slots before 2026-02-25.",
            "as_of": "2026-02-22",
            "decision_deadline": "2026-02-25",
            "budget_usd": "140",
            "objective": "cost_per_outcome",
            "success_event": "pickup_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "cancel_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10.0",
        },
    ]
    req_path = out_dir / "requests.csv"
    with open(req_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(requests[0].keys()))
        w.writeheader()
        w.writerows(requests)

    # Create clean SQLite tables
    for db in ("case_scopes.sqlite", "delivery_report.sqlite", "outcome_reports.sqlite", "secondary_reports.sqlite", "ad_limits.sqlite", "ads.sqlite", "ab_tests.sqlite"):
        (out_dir / db).unlink(missing_ok=True)

    with sqlite3.connect(out_dir / "case_scopes.sqlite") as c:
        c.execute("CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, eligible INTEGER, max_spend_usd REAL)")
        c.executemany(
            "INSERT INTO case_scopes VALUES (?,?,?,?,?,?)",
            [
                ("sc_d1_a", "demo_authority_conflict", "US", "Northeast", 1, 150.0),
                ("sc_d1_b", "demo_authority_conflict", "US", "Midwest", 1, 80.0),
                ("sc_d2_sea", "demo_discrete_guardrail", "US", "Seattle", 1, 120.0),
                ("sc_d2_bos", "demo_discrete_guardrail", "US", "Boston", 1, 120.0),
                ("sc_d3_ny", "demo_crop_and_infeasible_test", "US", "New York", 1, 110.0),
            ],
        )

    with sqlite3.connect(out_dir / "ads.sqlite") as c:
        c.execute("CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_source TEXT, brand TEXT, cta TEXT, ad_copy TEXT, media_path TEXT)")
        c.executemany(
            "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
            [
                ("ad_cl_1", "camp_demo_01", "campaign", "CloudLedger", "Book Demo", "Automate audit workflows.", "media/cloudledger_clean.jpg"),
                ("ad_cl_2", "camp_demo_01", "campaign", "CloudLedger", "Learn More", "Try instant reconciliation.", "media/trailvolt_silent.wav"),
                ("ad_tv_1", "camp_demo_02", "campaign", "TrailVolt", "Order Now", "Commute smarter.", "media/trailvolt_spoken.wav"),
                ("ad_tv_2", "camp_demo_02", "campaign", "TrailVolt", "Shop", "City pass bundle.", "media/trailvolt_silent.wav"),
                ("ad_cn_1", "camp_demo_03", "campaign", "CafeNova", "Order Pickup", "Fresh brew ready.", "media/cafenova_footer.jpg"),
            ],
        )

    with sqlite3.connect(out_dir / "delivery_report.sqlite") as c:
        c.execute("CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, delivery_date TEXT, spend_usd REAL)")
        c.executemany(
            "INSERT INTO delivery_report VALUES (?,?,?,?,?)",
            [
                ("del_d1_1", "sc_d1_a", "ad_cl_1", "2026-06-05", 100.0),
                ("del_d1_2", "sc_d1_b", "ad_cl_2", "2026-06-05", 100.0),
                ("del_d2_1", "sc_d2_sea", "ad_tv_1", "2026-06-05", 100.0),
                ("del_d2_2", "sc_d2_bos", "ad_tv_2", "2026-06-05", 100.0),
                ("del_d3_1", "sc_d3_ny", "ad_cn_1", "2026-02-15", 110.0),
            ],
        )

    with sqlite3.connect(out_dir / "outcome_reports.sqlite") as c:
        c.execute("CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, stage TEXT, event TEXT, count INTEGER, reported_on TEXT, measurement_definition TEXT)")
        c.executemany(
            "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?)",
            [
                ("out_d1_signed", "del_d1_1", "outcome", "qualified_demo", 25, "2026-06-12", "Signed reconciliation"),
                ("out_d1_dash", "del_d1_1", "outcome", "qualified_demo", 10, "2026-06-14", "Operational dashboard export"),
                ("out_d1_2", "del_d1_2", "outcome", "qualified_demo", 12, "2026-06-12", "Signed reconciliation"),
                ("out_d2_1", "del_d2_1", "outcome", "confirmed_order", 20, "2026-06-12", "Signed reconciliation"),
                ("out_d2_2", "del_d2_2", "outcome", "confirmed_order", 15, "2026-06-12", "Signed reconciliation"),
                ("out_d3_1", "del_d3_1", "outcome", "pickup_order", 30, "2026-02-20", "Signed reconciliation"),
            ],
        )

    with sqlite3.connect(out_dir / "secondary_reports.sqlite") as c:
        c.execute("CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, reported_on TEXT)")
        c.executemany(
            "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?)",
            [
                ("sec_d1_1", "del_d1_1", "no_show_rate", 4, 50, "2026-06-12"),
                ("sec_d1_2", "del_d1_2", "no_show_rate", 6, 50, "2026-06-12"),
                ("sec_d2_1", "del_d2_1", "refund_rate", 1, 20, "2026-06-12"),
                ("sec_d2_2", "del_d2_2", "refund_rate", 1, 20, "2026-06-12"),
                ("sec_d3_1", "del_d3_1", "cancel_rate", 2, 40, "2026-02-20"),
            ],
        )

    with sqlite3.connect(out_dir / "ad_limits.sqlite") as c:
        c.execute("CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, case_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, effective_on TEXT, reported_on TEXT, reason TEXT)")
        c.executemany(
            "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
            [
                ("lim_d3_701", "demo_crop_and_infeasible_test", "sc_d3_ny", "ad_cn_1", 110.0, "2026-02-18", "2026-02-18", "Signed placement cap $110 leaving $30 unallocated; standard slot $28 24/arm 12/day + 2d review; accel $22 16 req vs 13 avail."),
            ],
        )

    with contextlib.closing(sqlite3.connect(out_dir / "ab_tests.sqlite")) as c, c:
        c.execute("CREATE TABLE ab_tests (comparison_id TEXT PRIMARY KEY, case_id TEXT, arm_name TEXT, delivery_id TEXT, changed_element TEXT)")

    # Normalized authoritative discrete packages, experiment contracts, and creative restrictions
    for db in ("discrete_packages.sqlite", "experiment_contracts.sqlite", "creative_restrictions.sqlite"):
        (out_dir / db).unlink(missing_ok=True)

    with contextlib.closing(sqlite3.connect(out_dir / "discrete_packages.sqlite")) as c, c:
        c.execute("CREATE TABLE package_options (option_id TEXT, case_id TEXT, contract_version INTEGER, mutually_exclusive_with_json TEXT, PRIMARY KEY (option_id, contract_version))")
        c.execute("CREATE TABLE package_legs (option_id TEXT, contract_version INTEGER, leg_idx INTEGER, ad_id TEXT, scope_id TEXT, market TEXT, spend_usd REAL, outcomes REAL, contribution_per_outcome_usd REAL, sec_num INTEGER, sec_den INTEGER)")
        c.executemany(
            "INSERT INTO package_options VALUES (?,?,?,?)",
            [
                ("seattle_standalone", "demo_discrete_guardrail", 1, json.dumps(["bundle_sea_bos"])),
                ("boston_standalone", "demo_discrete_guardrail", 1, json.dumps(["bundle_sea_bos"])),
                ("bundle_sea_bos", "demo_discrete_guardrail", 1, json.dumps(["seattle_standalone", "boston_standalone"])),
            ],
        )
        c.executemany(
            "INSERT INTO package_legs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("seattle_standalone", 1, 0, "ad_tv_1", "sc_d2_sea", "Seattle", 60.0, 12.0, 0.0, 3, 20),
                ("boston_standalone", 1, 0, "ad_tv_2", "sc_d2_bos", "Boston", 60.0, 8.0, 0.0, 1, 20),
                ("bundle_sea_bos", 1, 0, "ad_tv_1", "sc_d2_sea", "Seattle", 42.0, 10.0, 0.0, 1, 12),
                ("bundle_sea_bos", 1, 1, "ad_tv_2", "sc_d2_bos", "Boston", 58.0, 7.0, 0.0, 1, 18),
            ],
        )

    with contextlib.closing(sqlite3.connect(out_dir / "experiment_contracts.sqlite")) as c, c:
        c.execute("CREATE TABLE experiment_slots (slot_name TEXT, case_id TEXT, contract_version INTEGER, arm_media_costs_json TEXT, one_time_setup_fee_usd REAL, required_per_arm INTEGER, available_per_arm INTEGER, daily_capacity_per_arm INTEGER, review_days INTEGER, start_date_iso TEXT, deadline_iso TEXT, PRIMARY KEY (slot_name, case_id, contract_version))")
        c.executemany(
            "INSERT INTO experiment_slots VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("Standard Slot", "demo_crop_and_infeasible_test", 1, json.dumps([14, 14]), 0.0, 24, 30, 12, 2, "2026-02-22", "2026-02-25"),
                ("Accelerated Slot", "demo_crop_and_infeasible_test", 1, json.dumps([11, 11]), 0.0, 16, 13, 16, 1, "2026-02-22", "2026-02-25"),
            ],
        )

    with contextlib.closing(sqlite3.connect(out_dir / "creative_restrictions.sqlite")) as c, c:
        c.execute("CREATE TABLE creative_restrictions (restriction_id TEXT PRIMARY KEY, case_id TEXT, ad_id TEXT, scope_id TEXT, restriction_type TEXT, rule_mode TEXT, pattern_value TEXT, window_start_ms INTEGER, window_end_ms INTEGER, crop_top_pct REAL, effective_on TEXT, reported_on TEXT, superseded_by TEXT)")
        c.executemany(
            "INSERT INTO creative_restrictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("res_cn_addr", "demo_crop_and_infeasible_test", "ad_cn_1", "sc_d3_ny", "address", "PROHIBITED", None, None, None, 80.0, "2026-02-18", "2026-02-18", None),
            ],
        )


if __name__ == "__main__":
    build_demo_dataset(Path(__file__).resolve().parents[1] / "examples" / "demo_campaign")
    print("Built synthetic demo campaign dataset cleanly.")
