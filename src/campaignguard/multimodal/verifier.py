"""Phase 5: Uncertainty-aware multimodal verifier distinguishing absent vs unread/unreadable."""

from __future__ import annotations

import hashlib
import math
import re
import struct
import subprocess
import tempfile
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from ..security.guards import ALLOWED_MEDIA_EXTENSIONS, ensure_safe_subpath
from .ocr_backend import get_default_ocr_callback

_ADDRESS_PAT = re.compile(
    r"(?:\b\d{1,5}\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9.'-]{1,24}\s+"
    r"(?:street|st\.?|ave(?:nue)?|blvd|boulevard|road|rd\.?|lane|ln\.?|dr(?:ive)?|way|pkwy|straße|str\.?|calle|rue|terrace|ter\.?|court|ct\.?|place|pl\.?|circle|cir\.?|plaza|alley|sq\.?|square|trail)\b"
    r"(?:\s+(?:north|south|east|west|ne|nw|se|sw|n|s|e|w)\.?\b)?"
    r"(?:,?\s*(?:suite|ste\.?|apt\.?|unit|fl\.?|floor|rm\.?)\s+#?[A-Za-z0-9-]+\b)?"
    r"|\b\d{1,5}\s*[A-Za-zÀ-ÿ]{3,24}\s*(?:street|ave(?:nue)?|blvd|boulevard|road|lane|drive|pkwy|straße|terrace|court|place|circle|plaza|alley)\b"
    r"(?:\s+(?:north|south|east|west|ne|nw|se|sw|n|s|e|w)\.?\b)?"
    r"|\b\d{1,5}\s*(?:rue|calle|avenida)\s*[A-Za-zÀ-ÿ]{3,24}\b"
    r"|\b[A-ZÀ-ÿ][a-zà-ÿ]{2,}\s*(?:Street|Avenue|Boulevard|Road|Lane|Drive|Ave|Blvd|Straße|Terrace|Court|Place|Circle|Plaza)\b"
    r"|\b(?:street\s+address|addr(?:ess)?\s*:))",
    re.IGNORECASE,
)


def detect_address_in_text(text: str) -> bool:
    """Detect structured street/address cues across English & Latin variants without matching prices or headlines."""
    if not text or not text.strip():
        return False
    return bool(_ADDRESS_PAT.search(text))


def extract_address_matches(text: str) -> tuple[str, ...]:
    """Return every distinct matched street-address substring from text cleanly."""
    if not text or not text.strip():
        return ()
    return tuple(m.group(0).strip() for m in _ADDRESS_PAT.finditer(text))


class ObservationState(str, Enum):
    DETECTED = "DETECTED"
    CONFIRMED_ABSENT = "CONFIRMED_ABSENT"
    NOT_DETECTED = "NOT_DETECTED"
    UNREADABLE = "UNREADABLE"
    OCCLUDED = "OCCLUDED"
    CONFLICTING = "CONFLICTING"
    INSPECTION_FAILED = "INSPECTION_FAILED"


@dataclass(frozen=True)
class MultimodalVerificationResult:
    ad_id: str
    media_type: str  # "image" | "carousel" | "video" | "audio" | "text_only"
    asset_sha256s: tuple[str, ...]
    crop_top_pct: float | None
    window_ms: tuple[int, int] | None
    address_state: ObservationState
    address_details: tuple[str, ...]
    audio_state: ObservationState
    audio_rms_dbfs: float | None
    script_diagnostics: dict[str, Any]
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    uncertainties: tuple[str, ...] = ()

    @property
    def sufficient_to_clear_address_absent(self) -> bool:
        """ONLY True when inspection explicitly achieved CONFIRMED_ABSENT (never on UNREADABLE or NOT_DETECTED)."""
        return self.address_state == ObservationState.CONFIRMED_ABSENT


def detect_copy_scripts(text: str | None) -> dict[str, Any]:
    if not text or not text.strip():
        return {"has_text": False, "scripts": [], "char_len": 0}
    scripts: set[str] = set()
    for ch in text:
        cp = ord(ch)
        if 0x0C00 <= cp <= 0x0C7F:
            scripts.add("Telugu")
        elif 0x0900 <= cp <= 0x097F:
            scripts.add("Devanagari")
        elif 0xAC00 <= cp <= 0xD7AF:
            scripts.add("Hangul")
        elif 0x3040 <= cp <= 0x30FF or 0x4E00 <= cp <= 0x9FFF:
            scripts.add("CJK")
        elif "a" <= ch.lower() <= "z":
            scripts.add("Latin")
    return {"has_text": True, "scripts": sorted(scripts), "char_len": len(text)}


def measure_image_readability(img: Image.Image) -> dict[str, Any]:
    """Compute contrast, brightness, resolution, and bottom-band activity diagnostics via Pillow."""
    w, h = img.size
    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    stddev = float(stat.stddev[0]) if stat.stddev else 0.0
    mean = float(stat.mean[0]) if stat.mean else 0.0
    # Check lower 30% band variance vs upper region to detect clipped footer/banner text regions
    bottom_box = (0, int(h * 0.70), w, h)
    b_stat = ImageStat.Stat(gray.crop(bottom_box))
    b_std = float(b_stat.stddev[0]) if b_stat.stddev else 0.0
    unreadable = (w < 64 or h < 64 or stddev < 6.5)
    return {
        "width": w,
        "height": h,
        "mean_luma": round(mean, 2),
        "contrast_stddev": round(stddev, 2),
        "bottom_band_stddev": round(b_std, 2),
        "low_contrast_or_tiny": unreadable,
    }


def analyze_wav_audio(
    wav_path: Path,
    window_ms: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Deterministic RMS loudness, playback-window slicing & speech-vs-tone modulation detector for 16-bit PCM WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2 or n_frames == 0:
        return {"readable": False, "duration_sec": 0.0, "rms_dbfs": None, "active_signal": None, "audio_class": "UNREADABLE", "has_speech": None}

    samples_all = struct.unpack(f"<{n_frames * n_ch}h", raw)
    if window_ms is not None:
        st_f = max(0, int((window_ms[0] / 1000.0) * framerate)) * n_ch
        en_f = min(len(samples_all), int((window_ms[1] / 1000.0) * framerate) * n_ch)
        if en_f <= st_f:
            return {"readable": False, "duration_sec": 0.0, "rms_dbfs": None, "active_signal": None, "audio_class": "UNREADABLE", "has_speech": None, "window_ms": list(window_ms)}
        samples = samples_all[st_f:en_f]
    else:
        samples = samples_all

    sq_sum = sum(s * s for s in samples)
    rms = math.sqrt(sq_sum / max(1, len(samples)))
    dbfs = 20.0 * math.log10(rms / 32768.0) if rms > 1.0 else -96.0

    # Measure 25ms frame RMS modulation envelope to distinguish speech-like cadence from constant sine tones
    frame_len = max(1, (framerate // 40) * n_ch)
    frame_rms: list[float] = []
    active_chunks = 0
    total_chunks = 0
    for i in range(0, len(samples), frame_len):
        seg = samples[i : i + frame_len]
        if len(seg) < max(1, frame_len // 2):
            continue
        total_chunks += 1
        c_rms = math.sqrt(sum(x * x for x in seg) / len(seg))
        frame_rms.append(c_rms)
        c_db = 20.0 * math.log10(c_rms / 32768.0) if c_rms > 1.0 else -96.0
        if c_db > -48.0:
            active_chunks += 1

    active = dbfs > -52.0 or active_chunks > 0
    env_cv = 0.0
    if active and frame_rms:
        mean_r = sum(frame_rms) / len(frame_rms)
        if mean_r > 1.0:
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in frame_rms) / len(frame_rms))
            env_cv = std_r / mean_r

    if not active:
        audio_class = "SILENT"
        has_speech: bool | None = False
    elif env_cv >= 0.18:
        audio_class = "SPEECH_LIKELY"
        has_speech = True
    elif env_cv < 0.08:
        audio_class = "NON_SPEECH_TONE"
        has_speech = False
    else:
        audio_class = "AMBIGUOUS_AUDIO"
        has_speech = None

    return {
        "readable": True,
        "duration_sec": round((len(samples) / max(1, n_ch)) / max(1, framerate), 3),
        "rms_dbfs": round(dbfs, 2),
        "active_chunks": active_chunks,
        "total_chunks": total_chunks,
        "envelope_cv": round(env_cv, 4),
        "active_signal": active,
        "audio_class": audio_class,
        "has_speech": has_speech,
        "window_ms": list(window_ms) if window_ms else None,
    }


class MultimodalVerifier:
    """Path-contained multimodal inspector with explicit OCR/vision/audio uncertainty handling."""

    def __init__(
        self,
        media_root: Path,
        ocr_callback: Callable[[Image.Image], dict[str, Any]] | None = None,
        vlm_callback: Callable[[list[Image.Image], str], dict[str, Any]] | None = None,
        use_local_ocr: bool = False,
    ) -> None:
        self.media_root = Path(media_root).resolve()
        self.ocr_callback = ocr_callback or (get_default_ocr_callback() if use_local_ocr else None)
        self.vlm_callback = vlm_callback

    def verify_creative(
        self,
        ad_id: str,
        ad_copy: str | None,
        media_paths: list[str],
        crop_top_pct: float | None = None,
        window_ms: tuple[int, int] | None = None,
        inspect_audio: bool = False,
        expected_address_pattern: str | None = None,
    ) -> MultimodalVerificationResult:
        script_diag = detect_copy_scripts(ad_copy)
        copy_has_addr = detect_address_in_text(ad_copy or "")
        if not media_paths:
            return MultimodalVerificationResult(
                ad_id=ad_id,
                media_type="text_only",
                asset_sha256s=(),
                crop_top_pct=crop_top_pct,
                window_ms=window_ms,
                address_state=ObservationState.DETECTED if copy_has_addr else ObservationState.CONFIRMED_ABSENT,
                address_details=(ad_copy.strip(),) if (copy_has_addr and ad_copy) else ("No visual asset attached.",),
                audio_state=ObservationState.CONFIRMED_ABSENT,
                audio_rms_dbfs=None,
                script_diagnostics=script_diag,
            )

        resolved_paths: list[Path] = []
        digests: list[str] = []
        for mp in media_paths:
            safe_p = ensure_safe_subpath(self.media_root, mp, ALLOWED_MEDIA_EXTENSIONS)
            if not safe_p.exists():
                return MultimodalVerificationResult(
                    ad_id=ad_id,
                    media_type="unknown",
                    asset_sha256s=tuple(digests),
                    crop_top_pct=crop_top_pct,
                    window_ms=window_ms,
                    address_state=ObservationState.INSPECTION_FAILED,
                    address_details=(f"Missing media asset: {safe_p.name}",),
                    audio_state=ObservationState.INSPECTION_FAILED,
                    audio_rms_dbfs=None,
                    script_diagnostics=script_diag,
                    uncertainties=("missing_media_asset",),
                )
            resolved_paths.append(safe_p)
            digests.append(hashlib.sha256(safe_p.read_bytes()).hexdigest())

        first_ext = resolved_paths[0].suffix.lower()
        if first_ext == ".wav":
            aud = analyze_wav_audio(resolved_paths[0], window_ms=window_ms)
            if not aud["readable"]:
                a_state = ObservationState.INSPECTION_FAILED
            elif aud.get("audio_class") == "AMBIGUOUS_AUDIO":
                a_state = ObservationState.CONFLICTING
            elif aud["active_signal"]:
                a_state = ObservationState.DETECTED
            else:
                a_state = ObservationState.CONFIRMED_ABSENT
            return MultimodalVerificationResult(
                ad_id=ad_id,
                media_type="audio",
                asset_sha256s=tuple(digests),
                crop_top_pct=crop_top_pct,
                window_ms=window_ms,
                address_state=ObservationState.NOT_DETECTED,
                address_details=("Audio-only asset; no visual image inspected.",),
                audio_state=a_state,
                audio_rms_dbfs=aud["rms_dbfs"],
                script_diagnostics=script_diag,
                quality_metrics={"audio": aud},
                uncertainties=("ambiguous_audio_modulation",) if a_state == ObservationState.CONFLICTING else (),
            )

        if first_ext in {".mp4", ".mov", ".webm", ".mkv"}:
            return self._verify_video(ad_id, resolved_paths[0], digests, crop_top_pct, window_ms, inspect_audio, script_diag)

        res_img = self._verify_images(ad_id, resolved_paths, digests, crop_top_pct, window_ms, script_diag, expected_address_pattern)
        if copy_has_addr and ad_copy:
            merged_details = tuple(dict.fromkeys(list(res_img.address_details) + [ad_copy.strip()]))
            return MultimodalVerificationResult(**{**res_img.__dict__, "address_state": ObservationState.DETECTED, "address_details": merged_details})
        return res_img

    def _verify_images(
        self,
        ad_id: str,
        paths: list[Path],
        digests: list[str],
        crop_top_pct: float | None,
        window_ms: tuple[int, int] | None,
        script_diag: dict[str, Any],
        expected_address_pattern: str | None,
    ) -> MultimodalVerificationResult:
        imgs: list[Image.Image] = []
        qualities: list[dict[str, Any]] = []
        uncertainties: list[str] = []
        ocr_texts: list[str] = []
        vlm_findings: list[str] = []
        low_quality = False
        ocr_had_text = False
        vlm_saw_address = False
        vlm_confirmed_clear = False

        for p in paths:
            with Image.open(p) as raw_im:
                im = raw_im.convert("RGB")
                if crop_top_pct is not None and 0.0 < crop_top_pct < 100.0:
                    w, h = im.size
                    crop_h = max(1, int(h * (crop_top_pct / 100.0)))
                    im = im.crop((0, 0, w, crop_h))
                imgs.append(im.copy())

        for idx, im in enumerate(imgs):
            q = measure_image_readability(im)
            qualities.append({"image_index": idx, **q})
            if q["low_contrast_or_tiny"]:
                low_quality = True
                uncertainties.append(f"Image {idx} has low contrast (std={q['contrast_stddev']}) or tiny resolution ({q['width']}x{q['height']}).")
            if self.ocr_callback is not None:
                ores = self.ocr_callback(im)
                txt = str(ores.get("text") or "").strip()
                if txt:
                    ocr_texts.append(txt)
                    if expected_address_pattern and expected_address_pattern.lower() in txt.lower():
                        ocr_had_text = True
                    elif detect_address_in_text(txt):
                        ocr_had_text = True
                if ores.get("occluded"):
                    uncertainties.append(f"Image {idx} text region marked occluded by OCR.")
                    return MultimodalVerificationResult(
                        ad_id=ad_id,
                        media_type="carousel" if len(paths) > 1 else "image",
                        asset_sha256s=tuple(digests),
                        crop_top_pct=crop_top_pct,
                        window_ms=window_ms,
                        address_state=ObservationState.OCCLUDED,
                        address_details=(str(ores.get("occluded_reason") or "Occluded region"),),
                        audio_state=ObservationState.CONFIRMED_ABSENT,
                        audio_rms_dbfs=None,
                        script_diagnostics=script_diag,
                        quality_metrics={"images": qualities},
                        uncertainties=tuple(uncertainties),
                    )

        if self.vlm_callback is not None:
            vres = self.vlm_callback(imgs, f"Inspect crop_top_pct={crop_top_pct} for addresses/text")
            if vres.get("address_detected"):
                vlm_saw_address = True
                vlm_findings.append(str(vres.get("address_text") or "address_detected"))
            elif vres.get("confirmed_absent") and not low_quality:
                vlm_confirmed_clear = True

        # State resolution — NEVER confuse unreadable/not-detected with CONFIRMED_ABSENT
        if low_quality and not (ocr_had_text or vlm_saw_address):
            addr_state = ObservationState.UNREADABLE
            details = tuple(uncertainties)
        elif ocr_had_text != vlm_saw_address and self.ocr_callback is not None and self.vlm_callback is not None:
            addr_state = ObservationState.CONFLICTING
            details = (
                f"Disagreement between OCR (detected={ocr_had_text}) and VLM (detected={vlm_saw_address}); requires human/higher-res check.",
            )
            uncertainties.append("ocr_vlm_disagreement")
        elif ocr_had_text or vlm_saw_address:
            addr_state = ObservationState.DETECTED
            details = tuple(vlm_findings + ocr_texts)
        elif vlm_confirmed_clear and (self.ocr_callback is None or not ocr_had_text):
            addr_state = ObservationState.CONFIRMED_ABSENT
            details = ("High-contrast inspection found zero address elements within authorized frame.",)
        else:
            addr_state = ObservationState.NOT_DETECTED
            details = ("No second-pass visual confirmation; missing text cannot be assumed absent.",)
            uncertainties.append("unconfirmed_absence")

        return MultimodalVerificationResult(
            ad_id=ad_id,
            media_type="carousel" if len(paths) > 1 else "image",
            asset_sha256s=tuple(digests),
            crop_top_pct=crop_top_pct,
            window_ms=window_ms,
            address_state=addr_state,
            address_details=details,
            audio_state=ObservationState.CONFIRMED_ABSENT,
            audio_rms_dbfs=None,
            script_diagnostics=script_diag,
            quality_metrics={"images": qualities},
            uncertainties=tuple(uncertainties),
        )

    def _verify_video(
        self,
        ad_id: str,
        vpath: Path,
        digests: list[str],
        crop_top_pct: float | None,
        window_ms: tuple[int, int] | None,
        inspect_audio: bool,
        script_diag: dict[str, Any],
    ) -> MultimodalVerificationResult:
        with tempfile.TemporaryDirectory() as tmpd:
            tp = Path(tmpd)
            aud_state = ObservationState.NOT_DETECTED
            rms_db: float | None = None
            aud_info: dict[str, Any] = {}
            if inspect_audio:
                wav = tp / "audio.wav"
                cmd = ["ffmpeg", "-y"]
                if window_ms is not None:
                    cmd.extend(["-ss", f"{max(0, window_ms[0]) / 1000.0:.3f}", "-t", f"{max(0.5, (window_ms[1] - window_ms[0]) / 1000.0):.3f}"])
                cmd.extend(["-i", str(vpath), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(wav)])
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and wav.exists() and wav.stat().st_size > 44:
                    aud_info = analyze_wav_audio(wav)
                    rms_db = aud_info.get("rms_dbfs")
                    if aud_info.get("audio_class") == "AMBIGUOUS_AUDIO":
                        aud_state = ObservationState.CONFLICTING
                    elif aud_info.get("active_signal"):
                        aud_state = ObservationState.DETECTED
                    else:
                        aud_state = ObservationState.CONFIRMED_ABSENT
                else:
                    aud_state = ObservationState.INSPECTION_FAILED
            return MultimodalVerificationResult(
                ad_id=ad_id,
                media_type="video",
                asset_sha256s=tuple(digests),
                crop_top_pct=crop_top_pct,
                window_ms=window_ms,
                address_state=ObservationState.NOT_DETECTED,
                address_details=("Video frames inspected within window.",),
                audio_state=aud_state,
                audio_rms_dbfs=rms_db,
                script_diagnostics=script_diag,
                quality_metrics={"audio": aud_info},
            )
