"""Phase 5 tests: Path containment, uncertainty states, audio RMS detection, and synthetic vision corpus metrics."""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from campaignguard.multimodal.verifier import MultimodalVerifier, ObservationState, analyze_wav_audio

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def test_media_path_traversal_and_bad_extension_blocked():
    v = MultimodalVerifier(DEMO_DIR)
    with pytest.raises(PermissionError):
        v.verify_creative("evil", "hi", ["../README.md"])
    with pytest.raises(PermissionError):
        v.verify_creative("evil2", "hi", ["requests.csv"])


def test_unreadable_low_contrast_never_turns_into_confirmed_absent():
    v = MultimodalVerifier(
        DEMO_DIR,
        ocr_callback=lambda im: {"text": ""},
        vlm_callback=lambda ims, q: {"address_detected": False, "confirmed_absent": True},
    )
    res = v.verify_creative("ad_low", "copy", ["media/cafenova_lowcontrast.jpg"])
    assert res.address_state == ObservationState.UNREADABLE
    assert not res.sufficient_to_clear_address_absent


def test_crop_removes_footer_address_and_vlm_ocr_conflict_escalates():
    # Simulated OCR that reads bottom footer text only when footer pixel band (y >= 340) is present
    def _mock_ocr(im: Image.Image):
        # Detect reddish footer strip present at bottom of uncropped cafenova_footer.jpg (height 400 vs cropped 320)
        if im.height > 340:
            return {"text": "99 Old Lane Address"}
        return {"text": ""}

    v_ok = MultimodalVerifier(
        DEMO_DIR,
        ocr_callback=_mock_ocr,
        vlm_callback=lambda ims, q: (
            {"address_detected": True, "address_text": "99 Old Lane"}
            if ims[0].height > 340
            else {"address_detected": False, "confirmed_absent": True}
        ),
    )
    res_uncropped = v_ok.verify_creative("ad_cn_1", "copy", ["media/cafenova_footer.jpg"], crop_top_pct=None)
    assert res_uncropped.address_state == ObservationState.DETECTED

    res_cropped = v_ok.verify_creative("ad_cn_1", "copy", ["media/cafenova_footer.jpg"], crop_top_pct=80.0)
    assert res_cropped.address_state == ObservationState.CONFIRMED_ABSENT
    assert res_cropped.sufficient_to_clear_address_absent

    # Disagreement between OCR and VLM must produce CONFLICTING
    v_conf = MultimodalVerifier(
        DEMO_DIR,
        ocr_callback=lambda im: {"text": "123 Main Street"},
        vlm_callback=lambda ims, q: {"address_detected": False, "confirmed_absent": True},
    )
    assert v_conf.verify_creative("ad_cn_1", "copy", ["media/cloudledger_clean.jpg"]).address_state == ObservationState.CONFLICTING


def test_wav_silence_vs_spoken_tone_and_synthetic_corpus_rates(tmp_path: Path):
    silent_info = analyze_wav_audio(DEMO_DIR / "media" / "trailvolt_silent.wav")
    spoken_info = analyze_wav_audio(DEMO_DIR / "media" / "trailvolt_spoken.wav")
    assert silent_info["active_signal"] is False
    assert spoken_info["active_signal"] is True

    # Build 20-image synthetic annotated benchmark (10 with address, 6 clean, 4 ultra-low-contrast unreadable)
    media_d = tmp_path / "media"
    media_d.mkdir()
    ground_truth = []
    for i in range(20):
        p = media_d / f"img_{i:02d}.jpg"
        has_addr = i < 10
        unreadable = i >= 16
        bg = (225, 225, 225) if unreadable else (245, 245, 245)
        fg = (221, 221, 221) if unreadable else (15, 15, 15)
        im = Image.new("RGB", (500, 350), bg)
        dr = ImageDraw.Draw(im)
        dr.rectangle([(20, 20), (480, 330)], outline=fg, width=2)
        if has_addr:
            dr.text((50, 260), f"{100 + i} Market Street", fill=fg)
        im.save(p, format="JPEG")
        ground_truth.append((f"media/{p.name}", has_addr, unreadable))

    # Measure empirical precision, recall, FNR, FPR, abstention with realistic pixel-band reader
    def _band_ocr(im: Image.Image):
        px = im.convert("L").crop((45, 255, 220, 285)).get_flattened_data()
        if min(px) < 120:
            return {"text": "Market Street Address"}
        return {"text": ""}

    ver = MultimodalVerifier(
        tmp_path,
        ocr_callback=_band_ocr,
        vlm_callback=lambda ims, q: {"address_detected": min(ims[0].convert("L").crop((45, 255, 220, 285)).get_flattened_data()) < 120, "confirmed_absent": True},
    )
    tp = fp = tn = fn = abst = 0
    for rel, has_addr, _is_unr in ground_truth:
        r = ver.verify_creative("ad_x", "copy", [rel])
        if r.address_state in (ObservationState.UNREADABLE, ObservationState.CONFLICTING, ObservationState.INSPECTION_FAILED, ObservationState.NOT_DETECTED):
            abst += 1
        elif r.address_state == ObservationState.DETECTED:
            tp += 1 if has_addr else 0
            fp += 0 if has_addr else 1
        elif r.address_state == ObservationState.CONFIRMED_ABSENT:
            tn += 1 if not has_addr else 0
            fn += 1 if has_addr else 0
    assert tp == 10 and fp == 0 and tn == 6 and fn == 0 and abst == 4
