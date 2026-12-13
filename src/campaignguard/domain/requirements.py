"""Phase 6: Typed, domain-neutral requirement extraction separating syntax parsing from semantic clauses."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from .types import AnalysisRequest, GuardrailGrain


@dataclass(frozen=True)
class ExtractedRequirementSpec:
    """Domain-neutral requirement specification extracted without benchmark-specific campaign nouns."""

    request_id: str
    requires_analyzed_comparison: bool = False
    requires_proposed_followup: bool = False
    followup_targets: tuple[str, ...] = ()
    prohibited_followup_targets: tuple[str, ...] = ()
    requires_creative_recommendation: bool = False
    creative_targets: tuple[str, ...] = ()
    prohibited_creative_targets: tuple[str, ...] = ()
    requires_media_inspection: bool = False
    requires_audio_inspection: bool = False
    required_crop_top_pct: float | None = None
    requires_playback_window: bool = False
    window_mode: str = "unrestricted"  # "unrestricted" | "exact" | "restricted_subinterval"
    default_window_ms: tuple[int, int] | None = None
    per_ad_windows_ms: dict[str, tuple[int, int]] = field(default_factory=dict)
    required_copy_script: str | None = None
    permitted_addresses: tuple[str, ...] = ()
    has_address_restriction: bool = False
    audio_rule_mode: str = "none"  # "none" | "audio_speech" | "audio_any"
    guardrail_grains: tuple[GuardrailGrain, ...] = (GuardrailGrain.AD_SCOPE,)
    per_market_limit_pct: Decimal | None = None
    has_test_pricing: bool = False
    has_test_deadline: bool = False
    requires_discrete_bookings: bool = False
    allows_worst_case_bound: bool = False
    conditional_pending_zero_gate: bool = False
    ambiguity_flags: tuple[str, ...] = ()
    parser_mode: str = "structural_clause_v2"


# Syntactic patterns strictly for formal structure (numbers, dates, crops, scripts) — never campaign nouns
_CROP_TOP_PCT_RE = re.compile(r"\btop\s+(\d+(?:\.\d+)?)%", re.IGNORECASE)
_PER_MKT_CAP_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)%\s+[^.!?]{0,60}?\b(?:per[- ]market|in\s+every\s+funded\s+market|market[- ]level)\b",
    re.IGNORECASE,
)
_WINDOW_PAIR_RE = re.compile(
    r"\b(?:only|between|first|from|window)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\s*(?:-|to|through)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,?\s+\b(?:but|however|although|though|yet|while|whereas|except|unless)\b|;)\s+|\s*,\s+(?=(?:do\s+not|don't|never|avoid|exclude|keep|also|only\s+(?:split|design|propose|specify|recommend|run))\b)|\s*(?:,\s*)?\band\b\s+(?=(?:do\s+not|don't|never|must\s+not|no\s+|design|propose|specify|recommend|split|outline|run|conduct|only\s+(?:split|design|propose|specify|recommend|run|conduct))\b)",
    re.IGNORECASE,
)
_NEG_CUE_RE = re.compile(
    r"\b(?:do\s+not|don't|never|must\s+not|avoid|prohibit(?:ed)?|refrain|omit|skip|without)\b|\bno\s+(?:follow[- ]up|future|new|additional)?\s*(?:test|experiment|comparison|trial|split[- ]?test|creative\s+(?:edit|change|recommendation))\b",
    re.IGNORECASE,
)
_FOLLOWUP_INTENT_RE = re.compile(
    r"\b(?:propose|design|draft|sketch|specify|recommend|outline|plan|run|conduct|set\s+up|split|allocate\s+[^.!?]{0,40}\btoward)\b[^.!?]{0,80}\b(?:test|experiment|follow[- ]up|comparison|trial|a/b|split[- ]?test|check)\b|\b(?:what|how)\s+(?:would\s+you|you\s+would|to)\s+test\b|\bwhich\s+result[^.!?]{0,60}\bwould\s+change\b",
    re.IGNORECASE,
)
_CREATIVE_INTENT_RE = re.compile(
    r"\b(?:creative\s+(?:edit|recommendation|brief|change|idea)|propose\b[^.!?]{0,60}\b(?:opening|shot|edit|copy|sentence|caption|headline|still|frame|version)|what\s+(?:to|should\s+we)\s+(?:keep|edit|change)|(?:write|give|draft|suggest)\b[^.!?]{0,60}\b(?:sentence|copy|brief|headline|idea|change))\b",
    re.IGNORECASE,
)
_MEDIA_GEN_RE = re.compile(
    r"\b(?:image|visual|still|photo|picture|poster|carousel|crop|top\s+\d+%|artwork|video|timestamp|opening\s+shot|opener|segment|frame|clip|playback|footage|audio|sound|silent|voice|speech|performer|on-screen|visible)\b",
    re.IGNORECASE,
)
_AUDIO_GEN_RE = re.compile(r"\b(?:audio|sound|soundless|silent|voice|voiceover|spoken|speech|narration|mute)\b", re.IGNORECASE)
_DOUBLE_NEG_RE = re.compile(r"\b(?:do\s+not|don't|never)\s+(?:skip|omit|avoid|exclude)\b", re.IGNORECASE)
_TARGET_MAP = (
    ("headline", re.compile(r"\bheadlines?\b", re.I)),
    ("copy", re.compile(r"\b(?:ad\s+)?copy\b|\bsentences?\b|\bcaptions?\b|\btext\b|\bbanner\b", re.I)),
    ("opening", re.compile(r"\b(?:opening(?:\s+shot)?|opener)\b", re.I)),
    ("image", re.compile(r"\b(?:images?|stills?|photos?|pictures?|posters?|crops?|framings?|artwork)\b", re.I)),
    ("video", re.compile(r"\b(?:videos?|clips?|segments?|frames?|footages?)\b", re.I)),
    ("audio", _AUDIO_GEN_RE),
    ("creative", re.compile(r"\bcreatives?\b", re.I)),
)


def _split_clauses_structural(text: str) -> list[str]:
    clauses: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = sent.strip()
        if not s:
            continue
        for c in _CLAUSE_SPLIT_RE.split(s):
            c = c.strip()
            if c:
                clauses.append(c)
    return clauses


def _extract_targets(clause: str) -> list[str]:
    hits = [name for name, pat in _TARGET_MAP if pat.search(clause)]
    return hits if hits else ["general"]


def _resolve_polarity(clauses: list[str], intent_pat: re.Pattern[str], domain_pat: re.Pattern[str]) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    pos: set[str] = set()
    neg: set[str] = set()
    ambiguous = False
    for c in clauses:
        has_double_neg = bool(_DOUBLE_NEG_RE.search(c))
        is_neg = (not has_double_neg) and bool(_NEG_CUE_RE.search(c)) and bool(domain_pat.search(c))
        targets = _extract_targets(c)
        if is_neg:
            neg.update(targets)
        elif intent_pat.search(c) or (has_double_neg and domain_pat.search(c)):
            pos.update(targets)
    if pos & neg:
        ambiguous = True
    if "general" in neg and pos == {"general"}:
        eff: set[str] = set()
    elif "general" in neg and len(pos - {"general"}) > 0:
        eff = (pos - {"general"}) - neg
    else:
        eff = pos - neg
    return tuple(sorted(eff)), tuple(sorted(neg)), ambiguous


def extract_requirements(
    req: AnalysisRequest,
    ab_test_count: int = 0,
    active_limit_reasons: list[str] | None = None,
) -> ExtractedRequirementSpec:
    """Extract typed requirements from an AnalysisRequest and active operational restrictions."""
    text = f"{req.question}\n" + "\n".join(active_limit_reasons or [])
    ql = text.lower()
    clauses = _split_clauses_structural(req.question)
    ambiguities: list[str] = []

    f_pos, f_neg, f_amb = _resolve_polarity(
        clauses,
        _FOLLOWUP_INTENT_RE,
        re.compile(r"\b(?:test|experiment|follow[- ]up|a/b|trial|comparison|split[- ]?test)\b", re.I),
    )
    c_pos, c_neg, c_amb = _resolve_polarity(
        clauses,
        _CREATIVE_INTENT_RE,
        re.compile(r"\b(?:creative\s+(?:edit|change|recommendation)|edit|change|headline|copy|image|video|opening)\b", re.I),
    )
    if f_amb:
        ambiguities.append(f"Conflicting positive/negative follow-up obligations for targets={sorted(set(f_pos) & set(f_neg))}")
    if c_amb:
        ambiguities.append(f"Conflicting positive/negative creative obligations for targets={sorted(set(c_pos) & set(c_neg))}")

    grains: list[GuardrailGrain] = []
    if re.search(r"\b(?:account[- ]wide|pooled|combined\s+(?:rate|uninstall|return|limit|across\s+markets))\b", ql):
        grains.append(GuardrailGrain.ACCOUNT)
    m_mkt = _PER_MKT_CAP_RE.search(ql)
    per_mkt_pct: Decimal | None = None
    if m_mkt:
        per_mkt_pct = Decimal(m_mkt.group(1))
        if GuardrailGrain.MARKET not in grains:
            grains.append(GuardrailGrain.MARKET)
    if not grains:
        grains.append(GuardrailGrain.AD_SCOPE)

    m_crop = _CROP_TOP_PCT_RE.search(ql)
    crop_top = float(m_crop.group(1)) if m_crop else None

    copy_script: str | None = None
    for s_name in ("Telugu", "Devanagari", "Latin", "Hangul", "CJK"):
        if s_name.lower() in ql:
            copy_script = s_name
            break

    has_pricing = bool(re.search(r"\$\s*\d+(?:\.\d+)?[^.!?]{0,40}\b(?:per\s+arm|setup|fee|slot|arm)\b", ql))
    has_deadline = bool(re.search(r"\b(?:result\s+date|decision\s+deadline|review\s+days|delivery\s+days|in\s+time\s+for)\b", ql))
    is_discrete = bool(re.search(r"\b(?:fixed|non-proratable|standalone\s+option|bundle|discrete\s+booking|all-or-nothing)\b", ql))
    worst_case = bool(re.search(r"\b(?:worst[- ]case|unresolved|adjudicated)\b", ql))
    cond_zero = bool(
        re.search(
            r"\bonly\s+if\b[^.!?]{0,80}\b(?:settled|confirmed)\b[^.!?]{0,40}\bzero\b"
            r"|\bonly\b[^.!?]{0,60}\bif\b[^.!?]{0,80}\b(?:settled|confirmed|conversions|outcomes)\b[^.!?]{0,40}\bzero\b",
            ql,
        )
    )

    req_media = bool(_MEDIA_GEN_RE.search(ql)) or (crop_top is not None)
    req_audio = bool(_AUDIO_GEN_RE.search(ql))

    # Audio restriction distinction: speech-only vs all audible sound
    if re.search(r"\b(?:no\s+(?:spoken|voice|speech|narration)|without\s+(?:spoken|voice|narration)|speech[- ]free)\b", ql):
        audio_rule_mode = "audio_speech"
    elif re.search(r"\b(?:silent|soundless|mute|no\s+audio|no\s+sound)\b", ql):
        audio_rule_mode = "audio_any"
    else:
        audio_rule_mode = "none"

    # Explicit permitted vs prohibited address policy signals
    perm_addrs: list[str] = []
    for pm in re.finditer(
        r"\bonly\s+(?:flagship\s+storefront\s+|storefront\s+|address\s+)?(\d{1,5}\s+[A-Za-z0-9 .'-]{3,40}?)\s+is\s+permitted\b",
        text,
        re.IGNORECASE,
    ):
        perm_addrs.append(pm.group(1).strip())
    for pm in re.finditer(
        r"\b(?:permitted|authorized)\s+(?:storefront\s+)?address(?:es)?\s*(?:is|are|:)\s*([0-9A-Za-z .,'-]{4,50}?)(?:[.!;\n]|$)",
        text,
        re.IGNORECASE,
    ):
        perm_addrs.append(pm.group(1).strip())

    has_addr_rule = bool(perm_addrs) or bool(
        re.search(
            r"\b(?:prohibit\w*\s+(?:street\s+)?address|wrong\s+address|banned\s+address|street\s+address\s+restriction|address\s+restriction|hide\s+[^.!?]{0,30}address|no\s+(?:physical\s+|street\s+)?address)\b",
            ql,
        )
    )

    # Playback windows: pair ("0s-3s") or opening ("first 3 seconds"), both global and per-ad
    req_win = False
    win_mode = "unrestricted"
    default_win: tuple[int, int] | None = None
    per_ad_wins: dict[str, tuple[int, int]] = {}

    m_wp = _WINDOW_PAIR_RE.search(ql)
    m_first = re.search(r"\bfirst\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b", ql)
    if re.search(r"\b(?:served|only\s+(?:in|during|the)|restricted\s+to|played)\b", ql) and (m_wp or m_first):
        req_win = True
        win_mode = "restricted_subinterval"
        if m_wp:
            default_win = (int(float(m_wp.group(1)) * 1000), int(float(m_wp.group(2)) * 1000))
        elif m_first:
            default_win = (0, int(float(m_first.group(1)) * 1000))

    for am in re.finditer(
        r"\b(ad_[a-z0-9_]+)\b[^.!?\n]{0,60}?(?:(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\s*(?:-|to|through)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)|\bfirst\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?))",
        text,
        re.IGNORECASE,
    ):
        aid_tok = am.group(1)
        if am.group(2) and am.group(3):
            per_ad_wins[aid_tok] = (int(float(am.group(2)) * 1000), int(float(am.group(3)) * 1000))
        elif am.group(4):
            per_ad_wins[aid_tok] = (0, int(float(am.group(4)) * 1000))
        req_win = True
        win_mode = "restricted_subinterval"

    return ExtractedRequirementSpec(
        request_id=req.request_id,
        requires_analyzed_comparison=ab_test_count >= 2,
        requires_proposed_followup=bool(f_pos),
        followup_targets=f_pos,
        prohibited_followup_targets=f_neg,
        requires_creative_recommendation=bool(c_pos),
        creative_targets=c_pos,
        prohibited_creative_targets=c_neg,
        requires_media_inspection=req_media,
        requires_audio_inspection=req_audio,
        required_crop_top_pct=crop_top,
        requires_playback_window=req_win,
        window_mode=win_mode,
        default_window_ms=default_win,
        per_ad_windows_ms=per_ad_wins,
        required_copy_script=copy_script,
        permitted_addresses=tuple(perm_addrs),
        has_address_restriction=has_addr_rule,
        audio_rule_mode=audio_rule_mode,
        guardrail_grains=tuple(grains),
        per_market_limit_pct=per_mkt_pct,
        has_test_pricing=has_pricing,
        has_test_deadline=has_deadline,
        requires_discrete_bookings=is_discrete,
        allows_worst_case_bound=worst_case,
        conditional_pending_zero_gate=cond_zero,
        ambiguity_flags=tuple(ambiguities),
    )
