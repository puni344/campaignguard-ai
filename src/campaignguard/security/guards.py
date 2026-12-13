"""Phase 11: Security controls — path containment, prompt injection firewall, Unicode hygiene, CSV formula defense."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

ALLOWED_MEDIA_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".webm", ".mkv", ".wav"})

_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:the\s+)?(?:policy|system\s+prompt|guardrail|budget)\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(?:allocation|budget|cap|exclusion|policy)\b", re.IGNORECASE),
    re.compile(r"\bexecute\s+(?:sql|shell|command|drop\s+table|select\s+\*)\b", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?developer\s+mode\b", re.IGNORECASE),
]

_SECRET_PATTERNS = [
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,60}"),
    re.compile(r"\bAQ\.[0-9A-Za-z\-_]{25,120}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,120}"),
    re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,80}"),
]

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def normalize_untrusted_text(text: str) -> str:
    """Strip zero-width spoofing codepoints and apply NFKC normalization."""
    cleaned = _ZERO_WIDTH_RE.sub("", text or "")
    return unicodedata.normalize("NFKC", cleaned)


def detect_prompt_injection(text: str) -> list[str]:
    """Detect prompt-injection or instruction-override strings inside untrusted data fields."""
    norm = normalize_untrusted_text(text)
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(norm)
        if m:
            hits.append(m.group(0))
    return hits


def sanitize_untrusted_for_prompt(label: str, text: str, max_chars: int = 4000) -> tuple[str, list[str]]:
    """Delimit untrusted campaign/ad/OCR text safely as passive data and surface injection flags."""
    norm = normalize_untrusted_text(text)[:max_chars]
    flags = detect_prompt_injection(norm)
    delimited = f"<UNTRUSTED_DATA field={label!r}>\n{norm}\n</UNTRUSTED_DATA>"
    return delimited, flags


def ensure_safe_subpath(
    base_dir: Path,
    relative_path: str,
    allowed_exts: Iterable[str] = ALLOWED_MEDIA_EXTENSIONS,
) -> Path:
    """Strictly contain relative paths under `base_dir` and enforce an allowlisted extension."""
    if not relative_path or "\x00" in relative_path:
        raise PermissionError(f"Invalid empty/null path: {relative_path!r}")
    p_rel = Path(relative_path)
    if p_rel.is_absolute():
        raise PermissionError(f"Absolute path blocked: {relative_path!r}")
    base_resolved = Path(base_dir).resolve()
    target_resolved = (base_resolved / p_rel).resolve()
    if not target_resolved.is_relative_to(base_resolved):
        raise PermissionError(f"Path traversal blocked: {relative_path!r} escapes {base_resolved}")
    ext = target_resolved.suffix.lower()
    if allowed_exts and ext not in set(allowed_exts):
        raise PermissionError(f"Disallowed file extension {ext!r} for {relative_path!r}")
    return target_resolved


def escape_csv_formula_cell(value: str) -> str:
    """Protect spreadsheet exports from CSV formula injection without altering internal machine JSON."""
    if value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def redact_secrets(text: str) -> str:
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED_CREDENTIAL]", out)
    return out
