"""Phase 3 Hardened Decision Orchestrator: authoritative contracts, per-placement entailment & audit isolation."""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..domain.certificate import (
    DecisionCertificate,
    ExclusionSummary,
    ExperimentSlotAssessment,
    GuardrailCheckSummary,
    SelectedAllocationEntry,
)
from ..domain.evidence import Claim, ClaimKind, EvidenceRecord, verify_claim_entailment
from ..domain.requirements import ExtractedRequirementSpec, extract_requirements
from ..domain.types import (
    AnalysisRequest,
    AuthorityTier,
    DecisionDisposition,
    GuardrailGrain,
    MeasurementStatus,
    Objective,
    parse_finite_decimal,
)
from ..engines.exclusions import ExclusionState, audit_candidate_exclusion, evaluate_exclusion_counterfactual
from ..engines.feasibility import assess_experiment_slot
from ..engines.metrics import CandidateEvaluation, check_threshold_exact, evaluate_candidate, round_2
from ..engines.optimizer import GuardrailSpec, SharedCapSpec, solve_continuous_lp, solve_discrete_milp
from ..engines.rationale import audit_rationale_against_certificate, render_certificate_rationale
from ..evaluation.uncertainty import evaluate_escalation_triggers
from ..multimodal.verifier import (
    MultimodalVerificationResult,
    MultimodalVerifier,
    ObservationState,
    extract_address_matches,
)
from ..security.guards import detect_prompt_injection
from ..storage.contracts import AuthoritativePackageOption, AuthoritativeRestriction
from ..storage.report_authority import resolve_ad_limits, resolve_outcome_for_delivery
from ..storage.sqlite_repo import ReadOnlySQLiteRepo
from .llm_adapter import INTERPRETATION_RESPONSE_SCHEMA, ModelAdapter, ModelUsageRecord, ProviderError

_ADDR_TOKEN_MAP = {
    "st": "street",
    "str": "strasse",
    "ave": "avenue",
    "av": "avenue",
    "blvd": "boulevard",
    "rd": "road",
    "ln": "lane",
    "dr": "drive",
    "ter": "terrace",
    "ct": "court",
    "pl": "place",
    "cir": "circle",
    "sq": "square",
    "pkwy": "parkway",
    "ste": "suite",
    "apt": "apartment",
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
}

_UNIT_MARKERS = {"suite", "apartment", "unit", "fl", "floor", "rm", "room", "bldg", "building"}


def _strict_int(val: Any, field_name: str) -> int:
    """Require an exact integer (never silently truncate floats or coerce booleans)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected integer for {field_name}, got {type(val).__name__}: {val!r}")
    return val


def _fold_unicode_ascii(txt: str) -> str:
    s = txt.replace("ß", "ss").replace("ẞ", "ss")
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch)).lower()


def _parse_address_components(txt: str) -> dict[str, Any]:
    """Normalize street address via NFKD accent folding and structured token/house/unit decomposition."""
    folded = _fold_unicode_ascii(txt)
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    norm_tokens = [_ADDR_TOKEN_MAP.get(tok, tok) for tok in raw_tokens]
    house_number: str | None = None
    body_tokens = norm_tokens
    if norm_tokens and norm_tokens[0].isdigit():
        house_number = norm_tokens[0]
        body_tokens = norm_tokens[1:]
    core_tokens = list(body_tokens)
    unit_tokens: list[str] = []
    for i, tok in enumerate(body_tokens):
        if tok in _UNIT_MARKERS:
            core_tokens = body_tokens[:i]
            unit_tokens = body_tokens[i:]
            break
    return {
        "raw": txt,
        "house_number": house_number,
        "core": tuple(core_tokens),
        "unit": tuple(unit_tokens),
        "all": tuple(norm_tokens),
        "has_ellipsis": "..." in txt or "…" in txt,
    }


def _addresses_exact_match(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        bool(a["all"])
        and bool(b["all"])
        and a["house_number"] == b["house_number"]
        and a["core"] == b["core"]
        and a["unit"] == b["unit"]
    )


def _addresses_partial_or_ambiguous(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Detect truncated, missing-house-number, missing-unit, or street-prefix containment overlaps."""
    if _addresses_exact_match(a, b) or not a["all"] or not b["all"]:
        return False
    # Different explicit house numbers ("245 Main Street" vs "45 Main Street") are distinct, NOT partial matches
    if a["house_number"] is not None and b["house_number"] is not None and a["house_number"] != b["house_number"]:
        return False
    # Same house number (or one missing house number) + prefix/subsequence street or omitted unit
    if a["house_number"] == b["house_number"]:
        ac, bc = a["core"], b["core"]
        if ac and bc and (ac[:len(bc)] == bc or bc[:len(ac)] == ac):
            return True
    if a["house_number"] is None or b["house_number"] is None:
        ca, cb = set(a["core"]), set(b["core"])
        if ca and cb and (ca <= cb or cb <= ca):
            return True
    return False


_DISCRETE_OPT_KEYS = {"option_id", "contract_version", "mutually_exclusive_with", "legs"}
_DISCRETE_LEG_KEYS = {
    "ad_id",
    "scope_id",
    "region",
    "spend_usd",
    "outcomes",
    "contribution_per_outcome_usd",
    "sec_num",
    "sec_den",
}
_EXP_SLOT_KEYS = {
    "slot_name",
    "contract_version",
    "arm_media_costs_usd",
    "one_time_setup_fee_usd",
    "required_per_arm",
    "available_per_arm",
    "daily_capacity_per_arm",
    "review_days",
    "start_date_iso",
    "deadline_iso",
}


def validate_discrete_contract_structure(
    req: AnalysisRequest,
    discrete_options: list[dict[str, Any]],
    ads: dict[str, dict[str, Any]],
    scopes: dict[str, dict[str, Any]],
    allowed_memberships: set[tuple[str, str]],
    ad_caps: dict[tuple[str, str], Decimal],
    auth_packages: list[AuthoritativePackageOption],
    allow_caller_contract_overrides: bool,
) -> list[dict[str, Any]]:
    """Enforce authoritative package contracts and reconstruct trusted canonical records cleanly."""
    if auth_packages:
        auth_by_id = {p.option_id: p.to_solver_dict() for p in auth_packages}
        seen_ids: set[str] = set()
        reconstructed: list[dict[str, Any]] = []
        for opt in discrete_options:
            if not isinstance(opt, dict):
                raise ValueError("Discrete option payload must be an object.")
            extra_opt_keys = set(opt.keys()) - _DISCRETE_OPT_KEYS
            if extra_opt_keys:
                raise ValueError(f"Unsupported caller-supplied fields on discrete option: {sorted(extra_opt_keys)}")
            oid = str(opt.get("option_id") or "")
            if not oid or oid in seen_ids:
                raise ValueError(f"Duplicate or empty discrete option_id: {oid!r}")
            seen_ids.add(oid)
            if oid not in auth_by_id:
                raise ValueError(f"Discrete option {oid!r} is not present in authoritative contract DB for {req.request_id!r}.")
            ref = auth_by_id[oid]
            if "contract_version" in opt and opt["contract_version"] is not None:
                if _strict_int(opt["contract_version"], "contract_version") != int(ref["contract_version"]):
                    raise ValueError(f"Altered contract_version on option {oid!r}.")
            if sorted(opt.get("mutually_exclusive_with", [])) != sorted(ref["mutually_exclusive_with"]):
                raise ValueError(f"Caller tampered mutual exclusivity on option {oid!r}.")
            c_legs = opt.get("legs") or []
            r_legs = ref["legs"]
            if len(c_legs) != len(r_legs):
                raise ValueError(f"Caller altered leg count on authoritative option {oid!r}.")
            for cl, rl in zip(c_legs, r_legs, strict=True):
                if not isinstance(cl, dict):
                    raise ValueError(f"Discrete leg on {oid!r} must be an object.")
                extra_leg_keys = set(cl.keys()) - _DISCRETE_LEG_KEYS
                if extra_leg_keys:
                    raise ValueError(f"Unsupported caller-supplied leg fields on {oid!r}: {sorted(extra_leg_keys)}")
                sn = _strict_int(cl.get("sec_num", 0), "sec_num")
                sd = _strict_int(cl.get("sec_den", 0), "sec_den")
                contrib_ok = True
                if "contribution_per_outcome_usd" in cl and cl["contribution_per_outcome_usd"] is not None:
                    contrib_ok = parse_finite_decimal(cl["contribution_per_outcome_usd"], "contribution_per_outcome_usd") == parse_finite_decimal(rl["contribution_per_outcome_usd"], "auth_contrib")
                if (
                    str(cl.get("ad_id")) != rl["ad_id"]
                    or str(cl.get("scope_id")) != rl["scope_id"]
                    or str(cl.get("region") or rl["region"]) != rl["region"]
                    or parse_finite_decimal(cl.get("spend_usd"), "spend_usd") != parse_finite_decimal(rl["spend_usd"], "auth_spend")
                    or parse_finite_decimal(cl.get("outcomes"), "outcomes") != parse_finite_decimal(rl["outcomes"], "auth_outcomes")
                    or not contrib_ok
                    or sn != int(rl["sec_num"])
                    or sd != int(rl["sec_den"])
                ):
                    raise ValueError(f"Caller altered authoritative economics/membership in option {oid!r} leg ({cl.get('ad_id')}, {cl.get('scope_id')}).")
            reconstructed.append(copy.deepcopy(ref))
        return reconstructed

    if not allow_caller_contract_overrides:
        raise ValueError(
            f"No authoritative discrete package contract exists in DB for {req.request_id!r}; caller-supplied economics rejected."
        )

    seen_ids = set()
    by_id = {str(o.get("option_id") or ""): o for o in discrete_options}
    sanitized: list[dict[str, Any]] = []
    for opt in discrete_options:
        oid = str(opt.get("option_id") or "")
        if not oid or not opt.get("legs") or oid in seen_ids:
            raise ValueError(f"Malformed or duplicate discrete option_id: {oid!r}")
        extra_opt_keys = set(opt.keys()) - _DISCRETE_OPT_KEYS
        if extra_opt_keys:
            raise ValueError(f"Unsupported fields on discrete option {oid!r}: {sorted(extra_opt_keys)}")
        seen_ids.add(oid)
        for mx in opt.get("mutually_exclusive_with", []):
            if mx not in by_id or oid not in by_id[mx].get("mutually_exclusive_with", []):
                raise ValueError(f"Unsupported asymmetric mutual exclusivity claim between {oid!r} and {mx!r}.")
        seen_legs: set[tuple[str, str]] = set()
        clean_legs: list[dict[str, Any]] = []
        for leg in opt["legs"]:
            extra_leg_keys = set(leg.keys()) - _DISCRETE_LEG_KEYS
            if extra_leg_keys:
                raise ValueError(f"Unsupported discrete leg fields on {oid!r}: {sorted(extra_leg_keys)}")
            aid = str(leg.get("ad_id") or "")
            sid = str(leg.get("scope_id") or "")
            if aid not in ads or sid not in scopes or (aid, sid) not in allowed_memberships:
                raise ValueError(f"Invalid ad-to-scope membership ({aid!r}, {sid!r}) in discrete leg.")
            if (aid, sid) in seen_legs:
                raise ValueError(f"Duplicate leg ({aid!r}, {sid!r}) inside discrete option {oid!r}.")
            seen_legs.add((aid, sid))
            if int(scopes[sid].get("eligible", 0)) != 1:
                raise ValueError(f"Discrete leg references ineligible scope_id {sid!r}.")
            exp_region = str(scopes[sid].get("region") or sid)
            if leg.get("region") and str(leg["region"]) != exp_region:
                raise ValueError(f"Fabricated market {leg['region']!r} != authoritative {exp_region!r} on scope {sid!r}.")
            sp = parse_finite_decimal(leg["spend_usd"], "leg.spend_usd")
            outs = parse_finite_decimal(leg["outcomes"], "leg.outcomes")
            cpo_val = parse_finite_decimal(leg.get("contribution_per_outcome_usd", 0), "leg.contribution_per_outcome_usd")
            sn = _strict_int(leg.get("sec_num", 0), "sec_num")
            sd = _strict_int(leg.get("sec_den", 0), "sec_den")
            if sp <= 0 or outs < 0 or cpo_val < 0 or sn < 0 or sd < 0 or (sd > 0 and sn > sd):
                raise ValueError(f"Invalid leg figures on ({aid}, {sid}).")
            scap = scopes[sid].get("max_spend_usd")
            if scap is not None and sp > parse_finite_decimal(scap, "scope.max_spend_usd"):
                raise ValueError(f"Discrete leg spend ${sp} exceeds scope cap ${scap}.")
            if (aid, sid) in ad_caps and sp > ad_caps[(aid, sid)]:
                raise ValueError(f"Discrete leg spend ${sp} exceeds ad limit ${ad_caps[(aid, sid)]}.")
            clean_legs.append({
                "ad_id": aid,
                "scope_id": sid,
                "region": exp_region,
                "spend_usd": str(sp),
                "outcomes": str(outs),
                "contribution_per_outcome_usd": str(cpo_val),
                "sec_num": sn,
                "sec_den": sd,
            })
        sanitized.append({
            "option_id": oid,
            "mutually_exclusive_with": list(opt.get("mutually_exclusive_with", [])),
            "legs": clean_legs,
        })
    return sanitized


def validate_experiment_contract_specs(
    req: AnalysisRequest,
    experiment_slot_specs: list[dict[str, Any]],
    auth_slots: list[dict[str, Any]],
    allow_caller_contract_overrides: bool,
) -> list[dict[str, Any]]:
    """Enforce authoritative experiment pricing/capacity/deadlines and reconstruct canonical slot records."""
    if auth_slots:
        auth_by_name = {s["slot_name"]: s for s in auth_slots}
        seen_names: set[str] = set()
        reconstructed: list[dict[str, Any]] = []
        for sl in experiment_slot_specs:
            if not isinstance(sl, dict):
                raise ValueError("Experiment slot spec must be an object.")
            extra_skeys = set(sl.keys()) - _EXP_SLOT_KEYS
            if extra_skeys:
                raise ValueError(f"Unsupported caller-supplied fields on experiment slot: {sorted(extra_skeys)}")
            sname = str(sl.get("slot_name") or "")
            if not sname or sname in seen_names:
                raise ValueError(f"Duplicate or empty experiment slot_name: {sname!r}")
            seen_names.add(sname)
            if sname not in auth_by_name:
                raise ValueError(f"Experiment slot {sname!r} does not exist in authoritative contract DB.")
            ref = auth_by_name[sname]
            if "contract_version" in sl and sl["contract_version"] is not None:
                if _strict_int(sl["contract_version"], "contract_version") != int(ref["contract_version"]):
                    raise ValueError(f"Altered contract_version on experiment slot {sname!r}.")
            for int_field in ("required_per_arm", "available_per_arm", "daily_capacity_per_arm", "review_days"):
                if int_field in sl and sl[int_field] is not None:
                    if _strict_int(sl[int_field], int_field) != ref[int_field]:
                        raise ValueError(f"Altered {int_field} on experiment slot {sname!r}.")
                elif int_field in sl and sl[int_field] != ref[int_field]:
                    raise ValueError(f"Altered {int_field} on experiment slot {sname!r}.")
            sl_costs = [parse_finite_decimal(x, "arm_media_cost") for x in (sl.get("arm_media_costs_usd") or [])]
            ref_costs = [parse_finite_decimal(x, "ref_arm_media_cost") for x in ref["arm_media_costs_usd"]]
            if (
                sl_costs != ref_costs
                or parse_finite_decimal(sl.get("one_time_setup_fee_usd", 0), "setup_fee") != parse_finite_decimal(ref["one_time_setup_fee_usd"], "ref_setup_fee")
                or sl.get("start_date_iso") != ref["start_date_iso"]
                or sl.get("deadline_iso") != ref["deadline_iso"]
            ):
                raise ValueError(f"Caller altered authoritative pricing/capacity/deadline parameters on slot {sname!r}.")
            reconstructed.append(copy.deepcopy(ref))
        return reconstructed

    if not allow_caller_contract_overrides:
        raise ValueError(
            f"No authoritative experiment contract exists in DB for {req.request_id!r}; caller-supplied capacity/pricing rejected."
        )

    seen_s: set[str] = set()
    sanitized_slots: list[dict[str, Any]] = []
    for sl in experiment_slot_specs:
        sname = str(sl.get("slot_name") or "")
        if not sname or sname in seen_s:
            raise ValueError(f"Malformed or duplicate slot_name: {sname!r}")
        extra_skeys = set(sl.keys()) - (_EXP_SLOT_KEYS | {"fee_usd"})
        if extra_skeys:
            raise ValueError(f"Unsupported fields on experiment slot {sname!r}: {sorted(extra_skeys)}")
        seen_s.add(sname)
        costs_raw = sl.get("arm_media_costs_usd", [sl.get("fee_usd", 0)])
        costs = [parse_finite_decimal(x, "arm_media_cost") for x in costs_raw]
        if not costs or any(c < 0 for c in costs):
            raise ValueError(f"Invalid arm_media_costs_usd in slot {sname!r}.")
        setup = parse_finite_decimal(sl.get("one_time_setup_fee_usd", 0), "one_time_setup_fee_usd")
        req_arm = _strict_int(sl["required_per_arm"], "required_per_arm") if sl.get("required_per_arm") is not None else None
        avail_arm = _strict_int(sl["available_per_arm"], "available_per_arm") if sl.get("available_per_arm") is not None else None
        cap_arm = _strict_int(sl["daily_capacity_per_arm"], "daily_capacity_per_arm") if sl.get("daily_capacity_per_arm") is not None else None
        rev_days = _strict_int(sl["review_days"], "review_days") if sl.get("review_days") is not None else None
        if (cap_arm is not None and cap_arm < 0) or (rev_days is not None and rev_days < 0) or (avail_arm is not None and avail_arm < 0) or (req_arm is not None and req_arm < 0):
            raise ValueError("Negative slot integer parameters rejected.")
        sanitized_slots.append({
            "slot_name": sname,
            "arm_media_costs_usd": [str(c) for c in costs],
            "one_time_setup_fee_usd": str(setup),
            "required_per_arm": req_arm,
            "available_per_arm": avail_arm,
            "daily_capacity_per_arm": cap_arm,
            "review_days": rev_days,
            "start_date_iso": sl.get("start_date_iso"),
            "deadline_iso": sl.get("deadline_iso"),
        })
    return sanitized_slots


def evaluate_placement_restriction_entailment(
    ad_id: str,
    scope_id: str,
    has_media: bool,
    mm: MultimodalVerificationResult,
    db_restrictions: list[AuthoritativeRestriction],
    req_spec: ExtractedRequirementSpec,
    has_ocr: bool,
) -> tuple[bool, bool, bool, str]:
    """Derive verified creative violation/incompleteness strictly from active restrictions + structured component matching."""
    scoped_db = [r for r in db_restrictions if r.ad_id == ad_id and (r.scope_id is None or r.scope_id == scope_id)]
    addr_rules = [r for r in scoped_db if r.restriction_type == "address"]
    audio_rules = [r for r in scoped_db if r.restriction_type in ("audio_speech", "audio_any")]

    violates = False
    incomplete = False
    reasons: list[str] = []
    rule_applies = bool(addr_rules or audio_rules)

    use_text_addr = not db_restrictions and req_spec.has_address_restriction
    use_text_audio = not db_restrictions and req_spec.audio_rule_mode != "none"
    if use_text_addr or use_text_audio:
        rule_applies = True

    if req_spec.requires_media_inspection and not has_media:
        rule_applies = True
        incomplete = True
        reasons.append("Mandatory visual media inspection requested but no visual media asset attached.")

    if req_spec.requires_media_inspection and has_media and mm.address_state in (ObservationState.INSPECTION_FAILED, ObservationState.OCCLUDED):
        rule_applies = True
        incomplete = True
        reasons.append(f"Requested media inspection failed ({mm.address_state.value}) on attached visual asset.")

    # 1. Structured Component-Level Address Entailment (defeats house-number, prefix, truncated, and accent bugs)
    if addr_rules or use_text_addr:
        if has_media and not has_ocr and mm.address_state in (ObservationState.NOT_DETECTED, ObservationState.UNREADABLE, ObservationState.INSPECTION_FAILED):
            incomplete = True
            reasons.append("Address restriction active on visual asset but OCR inspection unavailable/incomplete.")
        elif mm.address_state in (ObservationState.UNREADABLE, ObservationState.OCCLUDED, ObservationState.CONFLICTING, ObservationState.INSPECTION_FAILED):
            incomplete = True
            reasons.append(f"Visual inspection inconclusive ({mm.address_state.value}) under active address rule.")
        elif mm.address_state == ObservationState.NOT_DETECTED and has_media:
            incomplete = True
            reasons.append("Address absence NOT_DETECTED without second-pass VLM confirmation (unconfirmed absence).")
        elif mm.address_state == ObservationState.CONFIRMED_ABSENT and not has_media and (addr_rules or req_spec.requires_media_inspection):
            incomplete = True
            reasons.append("Active address restriction cannot clear silently when visual media asset is missing.")
        elif mm.address_state == ObservationState.DETECTED:
            extracted_tokens: list[str] = []
            for d in mm.address_details:
                if not d.strip():
                    continue
                matches = extract_address_matches(d)
                extracted_tokens.extend(matches if matches else (d.strip(),))
            detected_comps = [_parse_address_components(tok) for tok in extracted_tokens if tok.strip()]

            perm_comps = [_parse_address_components(r.pattern_value) for r in addr_rules if r.rule_mode == "PERMITTED_ONLY" and r.pattern_value]
            perm_comps.extend(_parse_address_components(p) for p in req_spec.permitted_addresses if not db_restrictions)
            prohib_comps = [_parse_address_components(r.pattern_value) for r in addr_rules if r.rule_mode == "PROHIBITED" and r.pattern_value]
            general_prohib = any(r.rule_mode == "PROHIBITED" and not r.pattern_value for r in addr_rules) or (use_text_addr and not perm_comps)

            # Explicitly check for conflicting PERMITTED_ONLY vs PROHIBITED rules (escalate!)
            rule_conflict = bool(perm_comps and general_prohib) or any(
                _addresses_exact_match(pc, bc) or _addresses_partial_or_ambiguous(pc, bc)
                for pc in perm_comps
                for bc in prohib_comps
            )
            if rule_conflict:
                incomplete = True
                reasons.append("Conflicting active PERMITTED_ONLY and PROHIBITED address rules require human resolution.")
            elif not detected_comps:
                incomplete = True
                reasons.append("Address detected without parseable components under active address restriction.")
            else:
                if prohib_comps:
                    exact_ban = [dc["raw"] for dc in detected_comps if any(_addresses_exact_match(dc, bc) for bc in prohib_comps)]
                    ambig_ban = [dc["raw"] for dc in detected_comps if any(_addresses_partial_or_ambiguous(dc, bc) or dc["has_ellipsis"] for bc in prohib_comps)]
                    if exact_ban:
                        violates = True
                        reasons.append(f"Detected address matches explicit PROHIBITED pattern: {exact_ban}.")
                    elif ambig_ban:
                        incomplete = True
                        reasons.append(f"Detected partial/ambiguous overlap with PROHIBITED pattern: {ambig_ban}.")
                if perm_comps and not violates and not incomplete:
                    matched_all = True
                    ambig_items: list[str] = []
                    bad_items: list[str] = []
                    for dc in detected_comps:
                        if dc["has_ellipsis"]:
                            matched_all = False
                            ambig_items.append(dc["raw"])
                        elif any(_addresses_exact_match(dc, pc) for pc in perm_comps):
                            continue
                        elif any(_addresses_partial_or_ambiguous(dc, pc) for pc in perm_comps):
                            matched_all = False
                            ambig_items.append(dc["raw"])
                        else:
                            matched_all = False
                            bad_items.append(dc["raw"])
                    if bad_items:
                        violates = True
                        reasons.append(f"Detected unpermitted address(es) {bad_items} violating PERMITTED_ONLY allowlist.")
                    elif ambig_items:
                        incomplete = True
                        reasons.append(f"Detected partial/truncated address overlap {ambig_items} cannot establish exact allowlist compliance.")
                    elif matched_all:
                        reasons.append(f"Every detected address achieved exact component-level match against PERMITTED_ONLY rule ({extracted_tokens}).")
                elif general_prohib and not perm_comps and not violates and not incomplete:
                    violates = True
                    reasons.append(f"Detected restricted street address under active PROHIBITED rule: {extracted_tokens}.")

    # 2. Audio / Speech Entailment (inside placement-specific served window_ms)
    if audio_rules or use_text_audio:
        a_mode = (
            "audio_any"
            if any(r.restriction_type == "audio_any" for r in audio_rules)
            else ("audio_speech" if audio_rules else req_spec.audio_rule_mode)
        )
        aud_meta = mm.quality_metrics.get("audio") or {}
        audio_class = aud_meta.get("audio_class")
        has_speech = aud_meta.get("has_speech")

        if mm.media_type in ("text_only", "image"):
            incomplete = True
            reasons.append(f"Active {a_mode} restriction cannot clear on {mm.media_type} asset without audio stream verification.")
        elif mm.audio_state in (ObservationState.INSPECTION_FAILED, ObservationState.CONFLICTING):
            incomplete = True
            reasons.append(f"Audio inspection failed/ambiguous ({mm.audio_state.value}) within window {mm.window_ms}.")
        elif a_mode == "audio_speech":
            if audio_class == "SPEECH_LIKELY" or (audio_class is None and mm.audio_state == ObservationState.DETECTED and has_speech is not False):
                violates = True
                reasons.append(f"Spoken speech detected inside served window {mm.window_ms}.")
            elif audio_class == "NON_SPEECH_TONE" or has_speech is False:
                reasons.append(f"Non-speech tone/sound observed ({audio_class}); permitted under speech-only restriction.")
            elif mm.audio_state == ObservationState.NOT_DETECTED:
                incomplete = True
                reasons.append("Audio window could not be verified under active speech restriction.")
        elif a_mode == "audio_any":
            if mm.audio_state == ObservationState.DETECTED or aud_meta.get("active_signal") is True:
                violates = True
                reasons.append(f"Audible sound detected inside served window {mm.window_ms} under silent rule.")
            elif mm.audio_state == ObservationState.NOT_DETECTED:
                incomplete = True
                reasons.append("Audio window unverified under active silent rule.")

    return violates, incomplete, rule_applies, " ".join(reasons)


class CampaignGuardOrchestrator:
    """Builds verified DecisionCertificates directly from authoritative SQLite/brief/media contracts."""

    def __init__(
        self,
        data_dir: Path,
        multimodal_verifier: MultimodalVerifier | None = None,
        model_adapter: ModelAdapter | None = None,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.repo = ReadOnlySQLiteRepo(self.data_dir)
        self.media_verifier = multimodal_verifier or MultimodalVerifier(self.data_dir)
        self.model_adapter = model_adapter

    def analyze_request(
        self,
        req: AnalysisRequest,
        prefer_signed: bool = True,
        discrete_options: list[dict[str, Any]] | None = None,
        experiment_slot_specs: list[dict[str, Any]] | None = None,
        selected_option_ids: list[str] | None = None,
        selected_slot_names: list[str] | None = None,
        shared_caps: list[SharedCapSpec] | None = None,
        authorized_overrides: list[dict[str, Any]] | None = None,
        custom_rationale: str | None = None,
        model_adapter: ModelAdapter | None = None,
        requested_mode: str = "SIMULATED_OFFLINE",
        allow_caller_contract_overrides: bool = False,
    ) -> tuple[DecisionCertificate, str]:
        """Execute end-to-end authoritative retrieval, contract binding, per-placement multimodal audit, LP/MILP, & escalation."""
        if prefer_signed is not True:
            raise ValueError("Mandatory signed-reconciliation authority hierarchy cannot be disabled by caller (prefer_signed=False prohibited).")
        brief = self.repo.get_campaign_brief(req.campaign_id)
        scopes = {s["scope_id"]: s for s in self.repo.get_scopes(req.request_id)}
        sids = list(scopes.keys())
        delivs = self.repo.get_deliveries(req.request_id, req.as_of, scope_ids=sids)
        dids = [d["delivery_id"] for d in delivs]
        ads = self.repo.get_ads(req.request_id, req.campaign_id, req.as_of, deliveries=delivs)
        out_reports = self.repo.get_outcome_reports(req.request_id, req.as_of, delivery_ids=dids)
        sec_reports = self.repo.get_secondary_reports(req.request_id, req.as_of, delivery_ids=dids)
        raw_lims = self.repo.get_ad_limits(req.request_id, req.campaign_id, req.as_of, scope_ids=set(sids))
        active_lims, superseded_lim_ids = resolve_ad_limits(raw_lims, req.as_of)
        ab_rows = self.repo.get_ab_tests(req.request_id, req.as_of, delivery_ids=set(dids))

        auth_packages = self.repo.get_authoritative_discrete_packages(req.request_id)
        auth_slots = self.repo.get_authoritative_experiment_slots(req.request_id)
        db_restrictions = self.repo.get_creative_restrictions(req.request_id, req.as_of)

        inj_flags = detect_prompt_injection(req.question) + detect_prompt_injection(brief)
        for ad in ads.values():
            inj_flags.extend(detect_prompt_injection(str(ad.get("ad_copy") or "")))

        req_spec: ExtractedRequirementSpec = extract_requirements(
            req,
            ab_test_count=len(ab_rows),
            active_limit_reasons=[str(l.get("reason") or "") for l in active_lims],
        )

        # Build typed EvidenceRecords index
        ev_records: dict[str, EvidenceRecord] = {}
        for sid, sc in scopes.items():
            ev_records[sid] = EvidenceRecord(
                source_id=sid, source_type="scope", request_id=req.request_id, campaign_id=req.campaign_id,
                authority_tier=AuthorityTier.SIGNED_AUDIT, scope_id=sid, market=sc.get("region"),
                quoted_fields={"eligible": sc.get("eligible"), "max_spend_usd": sc.get("max_spend_usd")},
            )
        for aid, ad in ads.items():
            ev_records[aid] = EvidenceRecord(
                source_id=aid, source_type="ad", request_id=req.request_id, campaign_id=req.campaign_id,
                authority_tier=AuthorityTier.OPERATIONAL_LOG, ad_id=aid,
                quoted_fields={"cta": ad.get("cta"), "ad_copy": ad.get("ad_copy")},
            )
        for lim in active_lims:
            ev_records[str(lim["limit_id"])] = EvidenceRecord(
                source_id=str(lim["limit_id"]), source_type="ad_limit", request_id=req.request_id,
                campaign_id=req.campaign_id, authority_tier=AuthorityTier.SIGNED_AUDIT,
                effective_on=lim.get("effective_on"), reported_on=lim.get("reported_on"),
                ad_id=lim.get("ad_id"), scope_id=lim.get("scope_id"),
                quoted_fields={"max_spend_usd": lim.get("max_spend_usd"), "reason": lim.get("reason")},
            )
        for r_db in db_restrictions:
            ev_records[r_db.restriction_id] = EvidenceRecord(
                source_id=r_db.restriction_id, source_type="creative_restriction", request_id=req.request_id,
                campaign_id=req.campaign_id, authority_tier=AuthorityTier.SIGNED_AUDIT,
                effective_on=r_db.effective_on, reported_on=r_db.reported_on,
                ad_id=r_db.ad_id, scope_id=r_db.scope_id,
                quoted_fields={"type": r_db.restriction_type, "mode": r_db.rule_mode, "pattern": r_db.pattern_value, "window_ms": r_db.window_ms},
            )

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in delivs:
            if d["ad_id"] in ads and d["scope_id"] in scopes:
                grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

        ad_caps: dict[tuple[str, str], Decimal] = {}
        for lim in active_lims:
            if lim.get("max_spend_usd") is not None and lim.get("ad_id") and lim.get("scope_id"):
                key = (str(lim["ad_id"]), str(lim["scope_id"]))
                val = Decimal(str(lim["max_spend_usd"]))
                ad_caps[key] = min(ad_caps[key], val) if key in ad_caps else val

        candidates: list[CandidateEvaluation] = []
        uncertainty_notes: list[str] = []
        if inj_flags:
            uncertainty_notes.append(f"Untrusted text contained ignored instruction-like patterns: {inj_flags}")

        total_confirmed_hist_outcomes = 0
        for (aid, sid), ds in sorted(grouped.items()):
            sc = scopes[sid]
            tot_spend = sum((Decimal(str(x["spend_usd"])) for x in ds), Decimal("0"))
            tot_out = 0
            out_status = MeasurementStatus.CONFIRMED
            s_ids: list[str] = [sid, aid]
            for d in ds:
                r_out = resolve_outcome_for_delivery(d["delivery_id"], out_reports, req.success_event, req.as_of, prefer_signed=prefer_signed)
                ev_records[r_out.report_id] = EvidenceRecord(
                    source_id=r_out.report_id, source_type="outcome_report", request_id=req.request_id,
                    campaign_id=req.campaign_id, authority_tier=r_out.authority_tier, reported_on=r_out.reported_on,
                    ad_id=aid, scope_id=sid, market=sc.get("region"), measurement_status=r_out.status,
                    unit=r_out.unit, quoted_fields={"value": r_out.count},
                )
                s_ids.append(r_out.report_id)
                if r_out.status != MeasurementStatus.CONFIRMED or r_out.count is None:
                    out_status = r_out.status
                else:
                    tot_out += r_out.count
                    total_confirmed_hist_outcomes += r_out.count

            dids_cand = {d["delivery_id"] for d in ds}
            rel_secs = [s for s in sec_reports if s["delivery_id"] in dids_cand and s.get("metric") == req.secondary_metric]
            sec_num, sec_den = 0, 0
            sec_status = MeasurementStatus.CONFIRMED if rel_secs else MeasurementStatus.UNAVAILABLE
            for d in ds:
                dsecs = [s for s in rel_secs if s["delivery_id"] == d["delivery_id"]]
                if not dsecs:
                    sec_status = MeasurementStatus.UNAVAILABLE
                    continue
                best_s = max(dsecs, key=lambda x: (str(x.get("reported_on") or ""), str(x.get("report_id") or "")))
                b_num = int(best_s.get("numerator") or 0)
                b_den = int(best_s.get("denominator") or 0)
                if b_den <= 0:
                    sec_status = MeasurementStatus.UNAVAILABLE
                sec_num += b_num
                sec_den += b_den
                sr_id = str(best_s["report_id"])
                s_ids.append(sr_id)
                sr_pct = round_2((Decimal(b_num) * Decimal("100")) / Decimal(b_den)) if b_den > 0 else None
                ev_records[sr_id] = EvidenceRecord(
                    source_id=sr_id, source_type="secondary_report", request_id=req.request_id,
                    campaign_id=req.campaign_id, authority_tier=AuthorityTier.OPERATIONAL_LOG,
                    reported_on=best_s.get("reported_on"), ad_id=aid, scope_id=sid, market=sc.get("region"),
                    measurement_status=MeasurementStatus.CONFIRMED if b_den > 0 else MeasurementStatus.UNAVAILABLE,
                    unit="percent", quoted_fields={"value": sr_pct},
                )

            candidates.append(
                evaluate_candidate(
                    ad_id=aid, scope=sc, spend_usd=tot_spend,
                    outcomes=tot_out if out_status == MeasurementStatus.CONFIRMED else None,
                    outcome_status=out_status, sec_num=sec_num, sec_den=sec_den, sec_status=sec_status,
                    objective=req.objective, operator=req.secondary_operator, limit_pct=req.secondary_limit_pct,
                    outcome_value_usd=req.outcome_value_usd, incentive_cost_usd=req.incentive_cost_usd or Decimal("0"),
                    ad_cap_usd=ad_caps.get((aid, sid)), source_ids=tuple(s_ids),
                )
            )

        allowed_memberships = set(grouped.keys()) | set(ad_caps.keys())
        for pkg in auth_packages:
            for lg in pkg.legs:
                allowed_memberships.add((lg.ad_id, lg.scope_id))

        resolved_discrete: list[dict[str, Any]] | None = None
        subset_restricted_search = False
        restricted_notes: list[str] = []
        if selected_option_ids is not None:
            if not auth_packages:
                raise ValueError(f"selected_option_ids passed for {req.request_id!r}, but no authoritative discrete_packages exist.")
            if not selected_option_ids or len(set(selected_option_ids)) != len(selected_option_ids):
                raise ValueError(f"Duplicate or empty selected_option_ids rejected: {selected_option_ids!r}")
            auth_map = {p.option_id: p.to_solver_dict() for p in auth_packages}
            resolved_discrete = []
            for oid in selected_option_ids:
                if oid not in auth_map:
                    raise ValueError(f"Unknown authoritative option_id {oid!r} for {req.request_id!r}.")
                resolved_discrete.append(copy.deepcopy(auth_map[oid]))
            full_oids = {p.option_id for p in auth_packages}
            if set(selected_option_ids) < full_oids:
                subset_restricted_search = True
                restricted_notes.append(
                    f"Subset-restricted search: evaluated caller-selected option subset {sorted(selected_option_ids)} "
                    f"rather than full authoritative catalog {sorted(full_oids)}; optimal within restricted subset only, NOT globally optimal."
                )
        elif discrete_options is not None:
            resolved_discrete = validate_discrete_contract_structure(
                req, discrete_options, ads, scopes, allowed_memberships, ad_caps, auth_packages, allow_caller_contract_overrides
            )
            if auth_packages:
                full_oids = {p.option_id for p in auth_packages}
                sel_oids = {o["option_id"] for o in resolved_discrete}
                if sel_oids < full_oids:
                    subset_restricted_search = True
                    restricted_notes.append(
                        f"Subset-restricted search: evaluated caller-filtered option subset {sorted(sel_oids)} "
                        f"rather than full authoritative catalog {sorted(full_oids)}; optimal within restricted subset only, NOT globally optimal."
                    )
        elif auth_packages and req_spec.requires_discrete_bookings:
            resolved_discrete = [p.to_solver_dict() for p in auth_packages]

        resolved_slots: list[dict[str, Any]] = []
        if selected_slot_names is not None:
            if not auth_slots:
                raise ValueError(f"selected_slot_names passed for {req.request_id!r}, but no authoritative experiment slots exist.")
            if not selected_slot_names or len(set(selected_slot_names)) != len(selected_slot_names):
                raise ValueError(f"Duplicate or empty selected_slot_names rejected: {selected_slot_names!r}")
            slot_map = {s["slot_name"]: s for s in auth_slots}
            for sname in selected_slot_names:
                if sname not in slot_map:
                    raise ValueError(f"Unknown authoritative slot_name {sname!r} for {req.request_id!r}.")
                resolved_slots.append(copy.deepcopy(slot_map[sname]))
            full_snames = {s["slot_name"] for s in auth_slots}
            if set(selected_slot_names) < full_snames:
                subset_restricted_search = True
                restricted_notes.append(
                    f"Subset-restricted search: evaluated caller-selected experiment slots {sorted(selected_slot_names)} "
                    f"of catalog {sorted(full_snames)}; NOT global slot optimality."
                )
        elif experiment_slot_specs is not None:
            resolved_slots = validate_experiment_contract_specs(req, experiment_slot_specs, auth_slots, allow_caller_contract_overrides)
        elif auth_slots:
            resolved_slots = [copy.deepcopy(s) for s in auth_slots]

        uncertainty_notes.extend(restricted_notes)

        active_adapter = model_adapter or self.model_adapter
        if requested_mode == "LIVE_GEMINI" and (active_adapter is None or active_adapter.mode != "live_gemini"):
            raise ProviderError("LIVE_GEMINI execution requested without a live-configured ModelAdapter.", retryable=False)

        model_payload: dict[str, Any] = {}
        usage_rec: ModelUsageRecord | None = None
        if active_adapter is not None:
            model_prompt = json.dumps(
                {
                    "request_id": req.request_id, "campaign_id": req.campaign_id, "objective": req.objective.value,
                    "budget_usd": str(req.budget_usd), "question": req.question,
                    "secondary_rule": f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
                    "candidate_ads": sorted({c.ad_id for c in candidates}),
                    "active_limits": [str(l.get("reason") or "") for l in active_lims],
                    "brief_excerpt": brief[:400],
                },
                sort_keys=True,
            )
            model_payload, usage_rec = active_adapter.interpret(model_prompt, response_schema=INTERPRETATION_RESPONSE_SCHEMA)
            m_grains = list(req_spec.guardrail_grains)
            if model_payload.get("require_pooled_account_guardrail") and GuardrailGrain.ACCOUNT not in m_grains:
                m_grains.append(GuardrailGrain.ACCOUNT)
            if model_payload.get("require_per_market_guardrail") and GuardrailGrain.MARKET not in m_grains:
                m_grains.append(GuardrailGrain.MARKET)
            req_spec = ExtractedRequirementSpec(
                **{
                    **req_spec.__dict__,
                    "guardrail_grains": tuple(m_grains),
                    "requires_audio_inspection": req_spec.requires_audio_inspection or bool(model_payload.get("require_audio_check")),
                    "requires_media_inspection": req_spec.requires_media_inspection or bool(model_payload.get("require_creative_audit")),
                    "requires_proposed_followup": req_spec.requires_proposed_followup or bool(model_payload.get("require_proposed_followup")),
                    "required_crop_top_pct": req_spec.required_crop_top_pct if req_spec.required_crop_top_pct is not None else model_payload.get("crop_top_pct"),
                }
            )
            for rf in model_payload.get("risk_flags") or []:
                uncertainty_notes.append(f"Model risk flag: {rf}")

        g_specs = [GuardrailSpec(grain=gr, operator=req.secondary_operator, limit_pct=req.secondary_limit_pct) for gr in req_spec.guardrail_grains]
        if req_spec.per_market_limit_pct is not None:
            g_specs = [
                GuardrailSpec(
                    grain=g.grain, operator=req.secondary_operator,
                    limit_pct=req_spec.per_market_limit_pct if g.grain == GuardrailGrain.MARKET else req.secondary_limit_pct,
                )
                for g in g_specs
            ]

        creative_findings: list[dict[str, Any]] = []
        verified_excluded_keys: set[tuple[str, str]] = set()
        ex_summaries: list[ExclusionSummary] = []
        cand_map = {(c.ad_id, c.scope_id): c for c in candidates}

        ad_to_keys: dict[str, list[tuple[str, str]]] = {}
        for k in cand_map:
            ad_to_keys.setdefault(k[0], []).append(k)
        for opt in resolved_discrete or []:
            for lg in opt.get("legs", []):
                k = (str(lg["ad_id"]), str(lg["scope_id"]))
                if k not in ad_to_keys.get(k[0], []):
                    ad_to_keys.setdefault(k[0], []).append(k)

        # Verify manual overrides cleanly (require valid ad-to-scope link, applicable evidence, & authorized role;
        # never present manual compliance exceptions as independently verified factual clearances!)
        verified_waived_keys: set[tuple[str, str]] = set()
        auth_ov_map: dict[tuple[str, str], dict[str, Any]] = {
            (str(o["ad_id"]), str(o["scope_id"])): o for o in (authorized_overrides or [])
        }
        for k, ov in sorted(auth_ov_map.items()):
            cand_recs_raw = [ev_records[x] for x in ov.get("source_ids", []) if x in ev_records]
            cited = [
                r for r in cand_recs_raw
                if (r.ad_id is None or r.ad_id == k[0]) and (r.scope_id is None or r.scope_id == k[1])
            ]
            membership_ok = k in allowed_memberships
            role_ok = str(ov.get("principal_role")) in ("compliance_lead", "admin")
            if not membership_ok or not cited or not role_ok:
                uncertainty_notes.append(f"Rejected manual override {ov.get('action')} on {k}: invalid membership, inapplicable citations, or insufficient role.")
                continue
            if ov.get("action") == "EXCLUDE":
                verified_excluded_keys.add(k)
                ex_summaries.append(
                    ExclusionSummary(
                        ad_id=k[0], scope_id=k[1], state=ExclusionState.VERIFIED_EXCLUSION.value,
                        reason=f"Authorized override by {ov.get('principal')}: {ov.get('rationale')}",
                        source_ids=tuple(r.source_id for r in cited), changes_optimal_allocation=True,
                    )
                )
            elif ov.get("action") == "WAIVE_EXCLUSION":
                verified_waived_keys.add(k)
                ex_summaries.append(
                    ExclusionSummary(
                        ad_id=k[0], scope_id=k[1], state="AUTHORIZED_MANUAL_WAIVER",
                        reason=f"Compliance exception waiver by {ov.get('principal')}: {ov.get('rationale')} (not independently verified clearance)",
                        source_ids=tuple(r.source_id for r in cited), changes_optimal_allocation=False,
                    )
                )
                uncertainty_notes.append(
                    f"Manual review exception applied ({k[0]}, {k[1]}) by {ov.get('principal')}: waived creative restriction is a compliance exception, not an independently verified factual clearance."
                )

        # Per-placement multimodal verification (fixes cross-scope window/crop leaks!)
        mm_cache: dict[tuple[str, float | None, tuple[int, int] | None, bool], MultimodalVerificationResult] = {}

        def _get_mm(aid_v: str, ad_obj: dict[str, Any], crop_v: float | None, win_v: tuple[int, int] | None, aud_v: bool) -> MultimodalVerificationResult:
            ck = (aid_v, crop_v, win_v, aud_v)
            if ck not in mm_cache:
                mm_cache[ck] = self.media_verifier.verify_creative(
                    ad_id=aid_v, ad_copy=ad_obj.get("ad_copy"), media_paths=ad_obj.get("media_paths") or [],
                    crop_top_pct=crop_v, window_ms=win_v, inspect_audio=aud_v,
                )
            return mm_cache[ck]

        for aid, ad in sorted(ads.items()):
            has_media = bool(ad.get("media_paths"))
            key_list = sorted(ad_to_keys.get(aid, []))
            if not key_list:
                ad_rests = [r for r in db_restrictions if r.ad_id == aid and r.scope_id is None]
                win_d = next((r.window_ms for r in ad_rests if r.window_ms is not None), None) or req_spec.per_ad_windows_ms.get(aid, req_spec.default_window_ms)
                crop_d = next((r.crop_top_pct for r in ad_rests if r.crop_top_pct is not None), req_spec.required_crop_top_pct)
                aud_d = req_spec.requires_audio_inspection or any(r.restriction_type in ("audio_speech", "audio_any", "playback_window") for r in ad_rests)
                mm_d = _get_mm(aid, ad, crop_d, win_d, aud_d)
                am = mm_d.quality_metrics.get("audio") or {}
                creative_findings.append({
                    "ad_id": aid, "scope_id": None, "media_type": mm_d.media_type,
                    "address_state": mm_d.address_state.value, "address_details": list(mm_d.address_details),
                    "audio_state": mm_d.audio_state.value, "audio_class": am.get("audio_class"),
                    "has_speech": am.get("has_speech"), "crop_top_pct": mm_d.crop_top_pct,
                    "window_ms": list(mm_d.window_ms) if mm_d.window_ms else None,
                    "scripts": mm_d.script_diagnostics.get("scripts", []), "uncertainties": list(mm_d.uncertainties),
                })
                continue

            for key_ad, key_sid in key_list:
                scoped_rests = [r for r in db_restrictions if r.ad_id == aid and (r.scope_id is None or r.scope_id == key_sid)]
                # Prefer scope-specific window/crop over wildcard ad rule
                scoped_specific = [r for r in scoped_rests if r.scope_id == key_sid]
                win_ms = next((r.window_ms for r in scoped_specific if r.window_ms is not None), None)
                if win_ms is None:
                    win_ms = next((r.window_ms for r in scoped_rests if r.window_ms is not None), None)
                if win_ms is None:
                    win_ms = req_spec.per_ad_windows_ms.get(aid, req_spec.default_window_ms)

                crop_pct = next((r.crop_top_pct for r in scoped_specific if r.crop_top_pct is not None), None)
                if crop_pct is None:
                    crop_pct = next((r.crop_top_pct for r in scoped_rests if r.crop_top_pct is not None), req_spec.required_crop_top_pct)

                need_audio = req_spec.requires_audio_inspection or any(r.restriction_type in ("audio_speech", "audio_any", "playback_window") for r in scoped_rests)
                mm = _get_mm(aid, ad, crop_pct, win_ms, need_audio)
                aud_meta = mm.quality_metrics.get("audio") or {}

                creative_findings.append({
                    "ad_id": aid, "scope_id": key_sid, "media_type": mm.media_type,
                    "address_state": mm.address_state.value, "address_details": list(mm.address_details),
                    "audio_state": mm.audio_state.value, "audio_class": aud_meta.get("audio_class"),
                    "has_speech": aud_meta.get("has_speech"), "crop_top_pct": mm.crop_top_pct,
                    "window_ms": list(mm.window_ms) if mm.window_ms else None,
                    "scripts": mm.script_diagnostics.get("scripts", []), "uncertainties": list(mm.uncertainties),
                })

                if (key_ad, key_sid) in verified_waived_keys:
                    continue
                ov_excl = auth_ov_map.get((key_ad, key_sid))
                if ov_excl and ov_excl.get("action") == "EXCLUDE" and (key_ad, key_sid) in verified_excluded_keys:
                    continue

                violates, incomplete, rule_applies, ent_reason = evaluate_placement_restriction_entailment(
                    ad_id=key_ad, scope_id=key_sid, has_media=has_media, mm=mm,
                    db_restrictions=db_restrictions, req_spec=req_spec, has_ocr=(self.media_verifier.ocr_callback is not None),
                )
                if not rule_applies or (not violates and not incomplete):
                    if ent_reason:
                        uncertainty_notes.append(f"Placement ({key_ad}, {key_sid}) cleared: {ent_reason}")
                    continue

                ev_id = f"mm_obs_{aid}_{key_sid}"
                ev_records[ev_id] = EvidenceRecord(
                    source_id=ev_id, source_type="multimodal_observation", request_id=req.request_id,
                    campaign_id=req.campaign_id, authority_tier=AuthorityTier.OPERATIONAL_LOG, ad_id=aid, scope_id=key_sid,
                    measurement_status=MeasurementStatus.CONFIRMED if not incomplete else MeasurementStatus.UNAVAILABLE,
                    quoted_fields={"address_state": mm.address_state.value, "audio_state": mm.audio_state.value, "audio_class": aud_meta.get("audio_class"), "window_ms": win_ms},
                )
                cited_recs = [ev_records[ev_id]] + [ev_records[r.restriction_id] for r in scoped_rests if r.restriction_id in ev_records]
                audit = audit_candidate_exclusion(
                    request_id=req.request_id, ad_id=key_ad, scope_id=key_sid,
                    scope_market=scopes.get(key_sid, {}).get("region"), as_of=req.as_of,
                    cited_records=cited_recs, observation_complete=not incomplete,
                    observation_violates_rule=True if violates else None, proposed_excluded=True,
                )
                if resolved_discrete:
                    audit = evaluate_exclusion_counterfactual(
                        audit,
                        lambda exclude_it, k=(key_ad, key_sid): (
                            (lambda sol: (sol.allocations, float(sol.objective_value)))(
                                solve_discrete_milp(
                                    budget_usd=req.budget_usd, options=resolved_discrete, guardrails=g_specs,
                                    objective=req.objective,
                                    scope_caps={sid_s: Decimal(str(sc_s["max_spend_usd"])) for sid_s, sc_s in scopes.items() if sc_s.get("max_spend_usd") is not None},
                                    ad_caps=ad_caps, incentive_cost_usd=req.incentive_cost_usd or Decimal("0"),
                                    excluded_keys=(verified_excluded_keys | ({k} if exclude_it else set())),
                                )
                            )
                        ),
                    )
                elif candidates:
                    audit = evaluate_exclusion_counterfactual(
                        audit,
                        lambda exclude_it, k=(key_ad, key_sid): (
                            (lambda sol: (sol.allocations, float(sol.objective_value)))(
                                solve_continuous_lp(
                                    req.budget_usd, candidates, shared_caps=shared_caps, objective=req.objective,
                                    excluded_keys=(verified_excluded_keys | ({k} if exclude_it else set())),
                                    guardrails=g_specs,
                                )
                            )
                        ),
                    )
                if audit.state == ExclusionState.VERIFIED_EXCLUSION:
                    verified_excluded_keys.add((key_ad, key_sid))
                if incomplete:
                    uncertainty_notes.append(f"Creative restriction unresolved on ({key_ad}, {key_sid}): {ent_reason}")
                ex_summaries.append(
                    ExclusionSummary(
                        ad_id=key_ad, scope_id=key_sid, state=audit.state.value,
                        reason=f"{ent_reason} | {'; '.join(audit.reasons)}".strip(" |"),
                        source_ids=audit.cited_source_ids, changes_optimal_allocation=audit.would_change_optimal_allocation,
                    )
                )

        if resolved_discrete:
            solver_rep = solve_discrete_milp(
                budget_usd=req.budget_usd, options=resolved_discrete, guardrails=g_specs, objective=req.objective,
                scope_caps={sid: Decimal(str(sc["max_spend_usd"])) for sid, sc in scopes.items() if sc.get("max_spend_usd") is not None},
                ad_caps=ad_caps, incentive_cost_usd=req.incentive_cost_usd or Decimal("0"),
                excluded_keys=verified_excluded_keys,
            )
        else:
            solver_rep = solve_continuous_lp(
                budget_usd=req.budget_usd, candidates=candidates, shared_caps=shared_caps,
                objective=req.objective, excluded_keys=verified_excluded_keys, guardrails=g_specs,
            )

        sel_entries: list[SelectedAllocationEntry] = []
        guardrail_checks: list[GuardrailCheckSummary] = []

        if resolved_discrete and solver_rep.selected_option_ids:
            sel_opt_set = set(solver_rep.selected_option_ids)
            chosen_legs = [l for o in resolved_discrete if o["option_id"] in sel_opt_set for l in o["legs"]]
            for o in resolved_discrete:
                if o["option_id"] not in sel_opt_set:
                    continue
                for l in o["legs"]:
                    sid, aid = str(l["scope_id"]), str(l["ad_id"])
                    sp, outs = Decimal(str(l["spend_usd"])), Decimal(str(l["outcomes"]))
                    sel_entries.append(
                        SelectedAllocationEntry(
                            ad_id=aid, scope_id=sid, market=str(l.get("region") or scopes.get(sid, {}).get("region") or sid),
                            allocation_usd=sp, primary_metric_name=req.objective.value,
                            primary_metric_value=round_2(sp / outs) if outs > 0 else None,
                            primary_unit="USD" if req.objective != Objective.MAX_CONFIRMED_OUTCOMES else "outcomes",
                            primary_status=MeasurementStatus.PROJECTED, expected_outcomes=outs, is_projected=True,
                            option_id=str(o["option_id"]),
                        )
                    )
            for gs in g_specs:
                if gs.grain == GuardrailGrain.ACCOUNT:
                    nm = sum(int(l.get("sec_num", 0)) for l in chosen_legs)
                    dn = sum(int(l.get("sec_den", 0)) for l in chosen_legs)
                    pct = round_2((Decimal(nm) * Decimal("100")) / Decimal(dn)) if dn > 0 else None
                    guardrail_checks.append(GuardrailCheckSummary(gs.grain, "account", req.secondary_metric, nm, dn, pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, check_threshold_exact(nm, dn, gs.operator, gs.limit_pct), True))
                elif gs.grain == GuardrailGrain.MARKET:
                    by_m: dict[str, list[int]] = {}
                    for l in chosen_legs:
                        m = str(l.get("region") or l["scope_id"])
                        by_m.setdefault(m, [0, 0])
                        by_m[m][0] += int(l.get("sec_num", 0))
                        by_m[m][1] += int(l.get("sec_den", 0))
                    for m, (nm, dn) in sorted(by_m.items()):
                        pct = round_2((Decimal(nm) * Decimal("100")) / Decimal(dn)) if dn > 0 else None
                        guardrail_checks.append(GuardrailCheckSummary(gs.grain, m, req.secondary_metric, nm, dn, pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, check_threshold_exact(nm, dn, gs.operator, gs.limit_pct), True))
        else:
            alloc_pairs: list[tuple[CandidateEvaluation, Decimal]] = []
            for a in solver_rep.allocations:
                aid, sid = str(a["ad_variant_id"]), str(a["scope"]["scope_id"])
                c = cand_map.get((aid, sid))
                sp = Decimal(str(a["allocation_usd"]))
                if c:
                    alloc_pairs.append((c, sp))
                if c and c.outcomes is not None and c.spend_usd > 0:
                    outs = round_2(sp * (Decimal(c.outcomes) / c.spend_usd))
                else:
                    outs = Decimal("0")
                sel_entries.append(
                    SelectedAllocationEntry(
                        ad_id=aid, scope_id=sid, market=c.market if c else sid, allocation_usd=sp,
                        primary_metric_name=req.objective.value, primary_metric_value=c.primary_value if c else None,
                        primary_unit="USD" if req.objective != Objective.MAX_CONFIRMED_OUTCOMES else "outcomes",
                        primary_status=c.primary_status if c else MeasurementStatus.UNAVAILABLE, expected_outcomes=outs, is_projected=False,
                    )
                )
            for gs in g_specs:
                if gs.grain == GuardrailGrain.AD_SCOPE:
                    target_cands = [c for c, _sp in alloc_pairs] if alloc_pairs else list(candidates)
                    for c in target_cands:
                        guardrail_checks.append(GuardrailCheckSummary(GuardrailGrain.AD_SCOPE, f"({c.ad_id}, {c.scope_id})", req.secondary_metric, c.sec_numerator, c.sec_denominator, c.secondary_pct, gs.operator, gs.limit_pct, c.secondary_status, c.meets_limit, False))
                elif gs.grain == GuardrailGrain.ACCOUNT and alloc_pairs:
                    num_d = sum((sp * Decimal(c.sec_numerator) / c.spend_usd for c, sp in alloc_pairs if c.spend_usd > 0), Decimal("0"))
                    den_d = sum((sp * Decimal(c.sec_denominator) / c.spend_usd for c, sp in alloc_pairs if c.spend_usd > 0), Decimal("0"))
                    pct = round_2((num_d * Decimal("100")) / den_d) if den_d > 0 else None
                    passes = (num_d * Decimal("100") <= gs.limit_pct * den_d + Decimal("0.01")) if (den_d > 0 and gs.operator == "<=") else (num_d * Decimal("100") >= gs.limit_pct * den_d if den_d > 0 else None)
                    guardrail_checks.append(GuardrailCheckSummary(gs.grain, "account", req.secondary_metric, int(round(num_d)), int(round(den_d)), pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, passes, True))
                elif gs.grain == GuardrailGrain.MARKET and alloc_pairs:
                    for mkt in sorted({c.market for c, _ in alloc_pairs}):
                        num_d = sum((sp * Decimal(c.sec_numerator) / c.spend_usd for c, sp in alloc_pairs if c.market == mkt and c.spend_usd > 0), Decimal("0"))
                        den_d = sum((sp * Decimal(c.sec_denominator) / c.spend_usd for c, sp in alloc_pairs if c.market == mkt and c.spend_usd > 0), Decimal("0"))
                        pct = round_2((num_d * Decimal("100")) / den_d) if den_d > 0 else None
                        passes = (num_d * Decimal("100") <= gs.limit_pct * den_d + Decimal("0.01")) if (den_d > 0 and gs.operator == "<=") else (num_d * Decimal("100") >= gs.limit_pct * den_d if den_d > 0 else None)
                        guardrail_checks.append(GuardrailCheckSummary(gs.grain, mkt, req.secondary_metric, int(round(num_d)), int(round(den_d)), pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, passes, True))

        slot_assessments: list[ExperimentSlotAssessment] = []
        for s_spec in resolved_slots:
            if req_spec.conditional_pending_zero_gate and total_confirmed_hist_outcomes > 0:
                slot_assessments.append(
                    ExperimentSlotAssessment(
                        slot_name=str(s_spec["slot_name"]),
                        fee_usd=sum((parse_finite_decimal(x) for x in s_spec.get("arm_media_costs_usd", [0])), Decimal("0")) + parse_finite_decimal(s_spec.get("one_time_setup_fee_usd", 0)),
                        available_budget_usd=solver_rep.unallocated_budget_usd,
                        required_per_arm=s_spec.get("required_per_arm"), available_per_arm=s_spec.get("available_per_arm"),
                        daily_capacity_per_arm=s_spec.get("daily_capacity_per_arm"), start_date_iso=s_spec.get("start_date_iso"),
                        delivery_days=None, review_days=s_spec.get("review_days"), estimated_readout_iso=None,
                        deadline_iso=s_spec.get("deadline_iso"), budget_ok=None, enrollment_ok=None, deadline_ok=None,
                        joint_feasible=False,
                        failure_reasons=(f"Conditional gate unmet: historical confirmed outcomes = {total_confirmed_hist_outcomes} > 0 (not zero).",),
                    )
                )
            else:
                slot_assessments.append(
                    assess_experiment_slot(
                        slot_name=str(s_spec["slot_name"]),
                        arm_media_costs_usd=s_spec.get("arm_media_costs_usd", [s_spec.get("fee_usd", 0)]),
                        one_time_setup_fee_usd=s_spec.get("one_time_setup_fee_usd", 0),
                        available_budget_usd=solver_rep.unallocated_budget_usd,
                        required_per_arm=s_spec.get("required_per_arm"), available_per_arm=s_spec.get("available_per_arm"),
                        daily_capacity_per_arm=s_spec.get("daily_capacity_per_arm"), review_days=s_spec.get("review_days"),
                        start_date_iso=s_spec.get("start_date_iso"), deadline_iso=s_spec.get("deadline_iso"),
                    )
                )

        claims: list[Claim] = []
        verifs = []
        for ent in sel_entries:
            cl = Claim(
                claim_id=f"alloc_{ent.ad_id}_{ent.scope_id}", kind=ClaimKind.ALLOCATION,
                request_id=req.request_id, statement=f"Fund ${ent.allocation_usd} on ({ent.ad_id}, {ent.scope_id})",
                target_ad_id=ent.ad_id, target_scope_id=ent.scope_id, target_market=ent.market,
            )
            cands_recs = [ev_records[sid_r] for sid_r in (cand_map.get((ent.ad_id, ent.scope_id)).source_ids if (ent.ad_id, ent.scope_id) in cand_map else (ent.scope_id, ent.ad_id)) if sid_r in ev_records]
            claims.append(cl)
            verifs.append(verify_claim_entailment(cl, cands_recs, req.as_of))

        prelim_cert = DecisionCertificate(
            request_id=req.request_id, campaign_id=req.campaign_id, as_of=req.as_of,
            objective=req.objective, budget_usd=req.budget_usd,
            selected_allocations=tuple(sel_entries), unallocated_budget_usd=solver_rep.unallocated_budget_usd,
            guardrail_checks=tuple(guardrail_checks), exclusions=tuple(ex_summaries),
            experiment_slots=tuple(slot_assessments), comparisons=(), creative_findings=tuple(creative_findings),
            claims=tuple(claims), claim_verifications=tuple(verifs),
            disposition=DecisionDisposition.VERIFIED_RECOMMENDATION,
            solver_name=solver_rep.solver_name, solver_status=solver_rep.solver_status,
            solver_optimal=solver_rep.optimality_verified, uncertainty_notes=tuple(uncertainty_notes),
            provenance={
                "superseded_ad_limit_ids": superseded_lim_ids,
                "authorized_overrides": authorized_overrides or [],
                "candidate_search_scope": "CALLER_RESTRICTED_SUBSET" if subset_restricted_search else "GLOBAL_AUTHORITATIVE_CATALOG",
                "evaluated_option_ids": [str(o["option_id"]) for o in (resolved_discrete or [])],
                "full_catalog_option_ids": [p.option_id for p in auth_packages],
                "evaluated_slot_names": [str(s["slot_name"]) for s in resolved_slots],
                "full_catalog_slot_names": [str(s["slot_name"]) for s in auth_slots],
            },
            execution_telemetry={
                "actual_execution_mode": usage_rec.mode if usage_rec else "SIMULATED_OFFLINE",
                "requested_mode": requested_mode,
                "model_calls": 1 if usage_rec and usage_rec.mode != "SIMULATED_OFFLINE" else 0,
                "provider": usage_rec.provider if usage_rec else "local_deterministic",
                "model": usage_rec.model if usage_rec else "none",
                "prompt_tokens": usage_rec.prompt_tokens if usage_rec else None,
                "completion_tokens": usage_rec.completion_tokens if usage_rec else None,
                "total_tokens": usage_rec.total_tokens if usage_rec else None,
                "retries": usage_rec.retries if usage_rec else 0,
                "latency_ms": usage_rec.latency_ms if usage_rec else 0.0,
                "usage_metadata_present": usage_rec.usage_metadata_present if usage_rec else False,
                "model_summary_note": model_payload.get("summary_note") if model_payload else None,
            },
        )

        disposition, triggers = evaluate_escalation_triggers(prelim_cert, req_spec.ambiguity_flags)
        cert = DecisionCertificate(**{**prelim_cert.__dict__, "disposition": disposition, "review_triggers": triggers})
        det_rationale = render_certificate_rationale(cert)
        if custom_rationale is not None:
            r_audit = audit_rationale_against_certificate(custom_rationale, cert)
            if r_audit.valid:
                final_cert = DecisionCertificate(**{**cert.__dict__, "rendered_rationale": custom_rationale})
                return final_cert, custom_rationale
            extra_notes = cert.uncertainty_notes + (f"Rejected contradictory custom rationale: {r_audit.contradictions + r_audit.missing_disclosures}",)
            cert_esc = DecisionCertificate(**{**cert.__dict__, "disposition": DecisionDisposition.HUMAN_REVIEW_REQUIRED, "uncertainty_notes": extra_notes})
            esc_rat = render_certificate_rationale(cert_esc)
            return DecisionCertificate(**{**cert_esc.__dict__, "rendered_rationale": esc_rat}), esc_rat

        final_cert = DecisionCertificate(**{**cert.__dict__, "rendered_rationale": det_rationale})
        return final_cert, det_rationale

    def process_batch(self, items: list[tuple[AnalysisRequest, dict[str, Any]]]) -> list[dict[str, Any]]:
        """Isolate every request in a batch so one malformed or failing case never aborts healthy siblings."""
        results: list[dict[str, Any]] = []
        for req, kwargs in items:
            try:
                cert, rationale = self.analyze_request(req, **kwargs)
                results.append({"request_id": req.request_id, "status": "ok", "certificate": cert, "rationale": rationale})
            except Exception as exc:
                results.append({"request_id": req.request_id, "status": "failed", "disposition": DecisionDisposition.PROCESSING_FAILED.value, "error": str(exc)})
        return results
