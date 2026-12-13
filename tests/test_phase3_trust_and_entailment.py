"""Phase 3 Targeted Regression Tests:
- Permitted vs prohibited vs superseded vs placement-specific creative restrictions
- Per-ad playback window enforcement (fixing window_ms=None)
- Speech-modulated WAV vs steady tone vs silent distinction
- NOT_DETECTED never promoted to CONFIRMED_ABSENT
- Placement-specific discrete counterfactual exclusion & review triggers
"""

from __future__ import annotations

import contextlib
import csv
import math
import sqlite3
import struct
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from campaignguard.domain.types import DecisionDisposition
from campaignguard.multimodal.verifier import MultimodalVerifier, ObservationState
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def _write_tone_vs_speech_wav(path: Path, kind: str) -> None:
    """Create 4s 16kHz PCM WAV: silent, constant 440Hz tone, speech-modulated bursts, or late-only speech (0-2s silent, 2-4s speech)."""
    sr = 16000
    n = sr * 4
    frames = bytearray()
    for i in range(n):
        t = i / sr
        if kind == "silent":
            val = 0
        elif kind == "constant_tone":
            val = int(7500 * math.sin(2.0 * math.pi * 440.0 * t))
        elif kind == "speech_bursts":
            # Syllabic amplitude envelope (~4 Hz active syllables + pauses) -> env_cv > 0.35
            env = 1.0 if int(t * 4) % 2 == 0 else 0.05
            val = int(9000 * env * math.sin(2.0 * math.pi * 210.0 * t))
        elif kind == "late_speech":
            # Silent first 2.0s; spoken bursts only during 2.2s - 4.0s
            if t < 2.1:
                val = 0
            else:
                env = 1.0 if int(t * 4) % 2 == 0 else 0.05
                val = int(9000 * env * math.sin(2.0 * math.pi * 220.0 * t))
        else:
            raise ValueError(kind)
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def _seed_multimodal_policy_fixture(root: Path, restriction_rows: list[tuple], copy_media: str = "img.jpg") -> None:
    (root / "campaign_briefs").mkdir(parents=True, exist_ok=True)
    (root / "campaign_briefs" / "camp_p3.md").write_text("# Camp P3\n- **Campaign ID** `camp_p3`\n", encoding="utf-8")
    (root / "media").mkdir(exist_ok=True)
    im = Image.new("RGB", (400, 260), (244, 244, 244))
    dr = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        f = ImageFont.load_default(size=24)
    dr.rectangle([(15, 15), (385, 245)], outline=(20, 20, 20), width=3)
    dr.text((40, 100), "Autumn Event Save 20%", fill=(20, 20, 20), font=f)
    im.save(root / "media" / "img.jpg", format="JPEG")
    _write_tone_vs_speech_wav(root / "media" / "tone.wav", "constant_tone")
    _write_tone_vs_speech_wav(root / "media" / "speech.wav", "speech_bursts")
    _write_tone_vs_speech_wav(root / "media" / "late_speech.wav", "late_speech")

    with open(root / "requests.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd",
            "objective", "success_event", "outcome_value_usd", "incentive_cost_usd",
            "secondary_metric", "secondary_operator", "secondary_limit_pct",
        ])
        w.writeheader()
        w.writerow({
            "case_id": "p3_case", "campaign_id": "camp_p3",
            "question": "Allocate $100 across placements and enforce active creative policies as of 2026-10-10.",
            "as_of": "2026-10-10", "decision_deadline": "2026-10-15", "budget_usd": "100",
            "objective": "cost_per_outcome", "success_event": "order",
            "outcome_value_usd": "", "incentive_cost_usd": "",
            "secondary_metric": "refund_rate", "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        })

    with contextlib.closing(sqlite3.connect(root / "case_scopes.sqlite")) as c, c:
        c.execute("CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, eligible INTEGER, max_spend_usd REAL)")
        c.executemany("INSERT INTO case_scopes VALUES (?,?,?,?,?,?)", [
            ("sc_ny", "p3_case", "US", "New York", 1, 100.0),
            ("sc_chi", "p3_case", "US", "Chicago", 1, 100.0),
        ])
    with contextlib.closing(sqlite3.connect(root / "ads.sqlite")) as c, c:
        c.execute("CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_source TEXT, brand TEXT, cta TEXT, ad_copy TEXT, media_path TEXT)")
        c.execute("INSERT INTO ads VALUES (?,?,?,?,?,?,?)", ("ad_p3", "camp_p3", "campaign", "P3", "Shop", "Flagship promo", f"media/{copy_media}"))
    with contextlib.closing(sqlite3.connect(root / "delivery_report.sqlite")) as c, c:
        c.execute("CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, delivery_date TEXT, spend_usd REAL)")
        c.executemany("INSERT INTO delivery_report VALUES (?,?,?,?,?)", [
            ("del_ny", "sc_ny", "ad_p3", "2026-10-01", 100.0),
            ("del_chi", "sc_chi", "ad_p3", "2026-10-01", 100.0),
        ])
    with contextlib.closing(sqlite3.connect(root / "outcome_reports.sqlite")) as c, c:
        c.execute("CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, stage TEXT, event TEXT, count INTEGER, reported_on TEXT, measurement_definition TEXT)")
        c.executemany("INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?)", [
            ("out_ny", "del_ny", "outcome", "order", 50, "2026-10-05", "Signed reconciliation"),
            ("out_chi", "del_chi", "outcome", "order", 25, "2026-10-05", "Signed reconciliation"),
        ])
    with contextlib.closing(sqlite3.connect(root / "secondary_reports.sqlite")) as c, c:
        c.execute("CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, reported_on TEXT)")
        c.executemany("INSERT INTO secondary_reports VALUES (?,?,?,?,?,?)", [
            ("sec_ny", "del_ny", "refund_rate", 1, 50, "2026-10-05"),
            ("sec_chi", "del_chi", "refund_rate", 1, 50, "2026-10-05"),
        ])
    with contextlib.closing(sqlite3.connect(root / "ad_limits.sqlite")) as c, c:
        c.execute("CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, case_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, effective_on TEXT, reported_on TEXT, reason TEXT)")
    with contextlib.closing(sqlite3.connect(root / "ab_tests.sqlite")) as c, c:
        c.execute("CREATE TABLE ab_tests (comparison_id TEXT PRIMARY KEY, case_id TEXT, arm_name TEXT, delivery_id TEXT, changed_element TEXT)")
    with contextlib.closing(sqlite3.connect(root / "creative_restrictions.sqlite")) as c, c:
        c.execute("CREATE TABLE creative_restrictions (restriction_id TEXT PRIMARY KEY, case_id TEXT, ad_id TEXT, scope_id TEXT, restriction_type TEXT, rule_mode TEXT, pattern_value TEXT, window_start_ms INTEGER, window_end_ms INTEGER, crop_top_pct REAL, effective_on TEXT, reported_on TEXT, superseded_by TEXT)")
        c.executemany("INSERT INTO creative_restrictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", restriction_rows)


def test_permitted_superseded_and_placement_specific_address_restrictions():
    """Verify: (1) Permitted address cleared, (2) Superseded ban ignored, (3) Same asset excluded only on banned placement."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        _seed_multimodal_policy_fixture(p, [
            # sc_ny prohibits any address; sc_chi permits 500 Michigan Ave; r_old superseded by r_new!
            ("r_old_ban", "p3_case", "ad_p3", "sc_chi", "address", "PROHIBITED", None, None, None, None, "2026-10-01", "2026-10-01", "r_chi_allow"),
            ("r_chi_allow", "p3_case", "ad_p3", "sc_chi", "address", "PERMITTED_ONLY", "500 Michigan Ave", None, None, None, "2026-10-04", "2026-10-04", None),
            ("r_ny_ban", "p3_case", "ad_p3", "sc_ny", "address", "PROHIBITED", None, None, None, None, "2026-10-01", "2026-10-01", None),
        ])
        orch = CampaignGuardOrchestrator(
            p,
            MultimodalVerifier(
                p,
                ocr_callback=lambda _im: {"text": "Visit 500 Michigan Ave"},
                vlm_callback=lambda _ims, _q: {"address_detected": True, "address_text": "500 Michigan Ave"},
            ),
        )
        req = orch.repo.load_requests("requests.csv")[0]
        cert, _ = orch.analyze_request(req)
        # sc_ny excluded; sc_chi cleared (superseded ban + permitted allowlist match) -> $100 funded on sc_chi!
        assert [(a.ad_id, a.scope_id, float(a.allocation_usd)) for a in cert.selected_allocations] == [("ad_p3", "sc_chi", 100.0)]
        assert any(ex.scope_id == "sc_ny" and ex.state == "VERIFIED_EXCLUSION" for ex in cert.exclusions)


def test_playback_window_and_speech_vs_tone_audio_entailment():
    """Verify: (1) window_ms=0..2000 ignores late speech at 2.2s-4.0s, (2) 440Hz tone allowed under audio_speech but blocked under audio_any."""
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "late"
        _seed_multimodal_policy_fixture(
            p1,
            [("r_win", "p3_case", "ad_p3", None, "audio_speech", "PROHIBITED", None, 0, 2000, None, "2026-10-01", "2026-10-01", None)],
            copy_media="late_speech.wav",
        )
        orch1 = CampaignGuardOrchestrator(p1)
        cert1, _ = orch1.analyze_request(orch1.repo.load_requests("requests.csv")[0])
        # Window [0, 2000] passed from DB -> late speech ignored -> funded cleanly!
        assert cert1.creative_findings[0]["window_ms"] == [0, 2000]
        assert cert1.creative_findings[0]["audio_state"] == ObservationState.CONFIRMED_ABSENT.value
        assert len(cert1.selected_allocations) == 1

        # Constant tone under speech-only restriction (`audio_speech`) -> cleared!
        p2 = Path(td) / "tone_speech"
        _seed_multimodal_policy_fixture(
            p2,
            [("r_sp", "p3_case", "ad_p3", None, "audio_speech", "PROHIBITED", None, 0, 4000, None, "2026-10-01", "2026-10-01", None)],
            copy_media="tone.wav",
        )
        orch2 = CampaignGuardOrchestrator(p2)
        cert2, _ = orch2.analyze_request(orch2.repo.load_requests("requests.csv")[0])
        assert cert2.creative_findings[0]["audio_class"] == "NON_SPEECH_TONE"
        assert cert2.creative_findings[0]["has_speech"] is False
        assert len(cert2.selected_allocations) == 1

        # Same tone under strict silent rule (`audio_any`) -> excluded cleanly!
        p3 = Path(td) / "tone_any"
        _seed_multimodal_policy_fixture(
            p3,
            [("r_sil", "p3_case", "ad_p3", None, "audio_any", "PROHIBITED", None, 0, 4000, None, "2026-10-01", "2026-10-01", None)],
            copy_media="tone.wav",
        )
        orch3 = CampaignGuardOrchestrator(p3)
        cert3, _ = orch3.analyze_request(orch3.repo.load_requests("requests.csv")[0])
        assert cert3.selected_allocations == ()
        assert all(ex.state == "VERIFIED_EXCLUSION" for ex in cert3.exclusions)


def test_not_detected_never_cleared_as_confirmed_absent():
    """Under active PROHIBITED address restriction, single-pass NOT_DETECTED (no VLM) must escalate REVIEW_REQUIRED."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        _seed_multimodal_policy_fixture(
            p,
            [("r_addr", "p3_case", "ad_p3", None, "address", "PROHIBITED", None, None, None, None, "2026-10-01", "2026-10-01", None)],
            copy_media="img.jpg",
        )
        # Real RapidOCR sees blank frame -> NOT_DETECTED without second VLM pass -> NEVER promoted to VERIFIED_RECOMMENDATION!
        orch = CampaignGuardOrchestrator(p, MultimodalVerifier(p, use_local_ocr=True))
        cert, _ = orch.analyze_request(orch.repo.load_requests("requests.csv")[0])
        assert cert.creative_findings[0]["address_state"] == ObservationState.NOT_DETECTED.value
        assert cert.disposition == DecisionDisposition.HUMAN_REVIEW_REQUIRED
        assert any(ex.state == "REVIEW_REQUIRED" for ex in cert.exclusions)
