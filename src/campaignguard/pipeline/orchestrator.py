"""Phase 12 & 13: End-to-end decision orchestrator with partial-failure isolation and certificate grounding."""

from __future__ import annotations

import json
import re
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
from ..multimodal.verifier import MultimodalVerifier, ObservationState
from ..security.guards import detect_prompt_injection
from ..storage.report_authority import resolve_ad_limits, resolve_outcome_for_delivery
from ..storage.sqlite_repo import ReadOnlySQLiteRepo
from .llm_adapter import INTERPRETATION_RESPONSE_SCHEMA, ModelAdapter, ModelUsageRecord, ProviderError


def validate_untrusted_caller_specs(
    req: AnalysisRequest,
    discrete_options: list[dict[str, Any]] | None,
    experiment_slot_specs: list[dict[str, Any]] | None,
    ads: dict[str, dict[str, Any]],
    scopes: dict[str, dict[str, Any]],
    candidates: list[CandidateEvaluation],
    ad_caps: dict[tuple[str, str], Decimal],
) -> None:
    """Reject forged caller-supplied discrete options or experiment slots before optimization."""
    cand_map = {(c.ad_id, c.scope_id): c for c in candidates}
    for opt in discrete_options or []:
        if not isinstance(opt, dict) or not opt.get("option_id") or not opt.get("legs"):
            raise ValueError(f"Malformed discrete option payload: {opt!r}")
        for leg in opt["legs"]:
            aid = str(leg.get("ad_id") or "")
            sid = str(leg.get("scope_id") or "")
            if aid not in ads:
                raise ValueError(f"Untrusted discrete leg references unknown ad_id {aid!r} for campaign {req.campaign_id!r}.")
            if sid not in scopes:
                raise ValueError(f"Untrusted discrete leg references unknown scope_id {sid!r} for request {req.request_id!r}.")
            if int(scopes[sid].get("eligible", 0)) != 1:
                raise ValueError(f"Untrusted discrete leg attempts to fund ineligible scope_id {sid!r}.")
            sp = parse_finite_decimal(leg["spend_usd"], "leg.spend_usd")
            outs = parse_finite_decimal(leg["outcomes"], "leg.outcomes")
            sn = int(leg.get("sec_num", 0))
            sd = int(leg.get("sec_den", 0))
            if sp <= 0 or outs < 0 or sn < 0 or sd < 0 or (sd > 0 and sn > sd):
                raise ValueError(f"Invalid economic/secondary leg figures on ({aid}, {sid}).")
            scap = scopes[sid].get("max_spend_usd")
            if scap is not None and sp > parse_finite_decimal(scap, "scope.max_spend_usd"):
                raise ValueError(f"Discrete leg spend ${sp} exceeds authoritative scope cap ${scap} on {sid!r}.")
            if (aid, sid) in ad_caps and sp > ad_caps[(aid, sid)]:
                raise ValueError(f"Discrete leg spend ${sp} exceeds authoritative ad limit ${ad_caps[(aid, sid)]} on ({aid}, {sid}).")
            hist = cand_map.get((aid, sid))
            if hist and hist.efficiency_per_dollar is not None and hist.efficiency_per_dollar > 0 and sp > 0:
                leg_eff = outs / sp
                if leg_eff > hist.efficiency_per_dollar * Decimal("5"):
                    raise ValueError(
                        f"Forged discrete leg efficiency ({leg_eff:.4f} outcomes/$) on ({aid}, {sid}) "
                        f"exceeds authoritative baseline ({hist.efficiency_per_dollar:.4f}) by >5x."
                    )

    for sl in experiment_slot_specs or []:
        if not isinstance(sl, dict) or not sl.get("slot_name"):
            raise ValueError(f"Malformed experiment slot spec: {sl!r}")
        costs = sl.get("arm_media_costs_usd", [sl.get("fee_usd", 0)])
        if not costs or any(parse_finite_decimal(x, "arm_media_cost") < 0 for x in costs):
            raise ValueError(f"Invalid negative/empty arm_media_costs_usd in slot {sl.get('slot_name')!r}.")
        parse_finite_decimal(sl.get("one_time_setup_fee_usd", 0), "one_time_setup_fee_usd")
        if sl.get("daily_capacity_per_arm") is not None and int(sl["daily_capacity_per_arm"]) < 0:
            raise ValueError("Negative daily_capacity_per_arm rejected.")
        if sl.get("review_days") is not None and int(sl["review_days"]) < 0:
            raise ValueError("Negative review_days rejected.")
        if sl.get("available_per_arm") is not None and int(sl["available_per_arm"]) < 0:
            raise ValueError("Negative available_per_arm rejected.")


class CampaignGuardOrchestrator:
    """Builds verified DecisionCertificates directly from SQLite/brief/media evidence with isolation."""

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
        shared_caps: list[SharedCapSpec] | None = None,
        exclusion_overrides: dict[tuple[str, str], dict[str, Any]] | None = None,
        custom_rationale: str | None = None,
        model_adapter: ModelAdapter | None = None,
        requested_mode: str = "SIMULATED_OFFLINE",
        verify_untrusted_inputs: bool = True,
    ) -> tuple[DecisionCertificate, str]:
        """Execute end-to-end retrieval, authority resolution, exclusions, LP/MILP optimization, feasibility, and escalation."""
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
                source_id=sid,
                source_type="scope",
                request_id=req.request_id,
                campaign_id=req.campaign_id,
                authority_tier=AuthorityTier.SIGNED_AUDIT,
                scope_id=sid,
                market=sc.get("region"),
                quoted_fields={"eligible": sc.get("eligible"), "max_spend_usd": sc.get("max_spend_usd")},
            )
        for aid, ad in ads.items():
            ev_records[aid] = EvidenceRecord(
                source_id=aid,
                source_type="ad",
                request_id=req.request_id,
                campaign_id=req.campaign_id,
                authority_tier=AuthorityTier.OPERATIONAL_LOG,
                ad_id=aid,
                quoted_fields={"cta": ad.get("cta"), "ad_copy": ad.get("ad_copy")},
            )
        for lim in active_lims:
            ev_records[str(lim["limit_id"])] = EvidenceRecord(
                source_id=str(lim["limit_id"]),
                source_type="ad_limit",
                request_id=req.request_id,
                campaign_id=req.campaign_id,
                authority_tier=AuthorityTier.SIGNED_AUDIT,
                effective_on=lim.get("effective_on"),
                reported_on=lim.get("reported_on"),
                ad_id=lim.get("ad_id"),
                scope_id=lim.get("scope_id"),
                quoted_fields={"max_spend_usd": lim.get("max_spend_usd"), "reason": lim.get("reason")},
            )

        # Group deliveries per (ad_id, scope_id) & resolve authoritative outcome + secondary reports
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in delivs:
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

        for (aid, sid), ds in sorted(grouped.items()):
            sc = scopes[sid]
            tot_spend = sum((Decimal(str(x["spend_usd"])) for x in ds), Decimal("0"))
            tot_out = 0
            out_status = MeasurementStatus.CONFIRMED
            s_ids: list[str] = [sid, aid]
            for d in ds:
                r_out = resolve_outcome_for_delivery(d["delivery_id"], out_reports, req.success_event, req.as_of, prefer_signed=prefer_signed)
                ev_records[r_out.report_id] = EvidenceRecord(
                    source_id=r_out.report_id,
                    source_type="outcome_report",
                    request_id=req.request_id,
                    campaign_id=req.campaign_id,
                    authority_tier=r_out.authority_tier,
                    reported_on=r_out.reported_on,
                    ad_id=aid,
                    scope_id=sid,
                    market=sc.get("region"),
                    measurement_status=r_out.status,
                    unit=r_out.unit,
                    quoted_fields={"value": r_out.count},
                )
                s_ids.append(r_out.report_id)
                if r_out.status != MeasurementStatus.CONFIRMED or r_out.count is None:
                    out_status = r_out.status
                else:
                    tot_out += r_out.count

            # Secondary aggregation across deliveries for candidate
            dids = {d["delivery_id"] for d in ds}
            rel_secs = [s for s in sec_reports if s["delivery_id"] in dids and s.get("metric") == req.secondary_metric]
            # Pick latest/highest-authority per delivery
            sec_num, sec_den = 0, 0
            sec_status = MeasurementStatus.CONFIRMED if rel_secs else MeasurementStatus.UNAVAILABLE
            for d in ds:
                dsecs = [s for s in rel_secs if s["delivery_id"] == d["delivery_id"]]
                if not dsecs:
                    sec_status = MeasurementStatus.UNAVAILABLE
                    continue
                best_s = max(dsecs, key=lambda x: (str(x.get("reported_on") or ""), str(x.get("report_id") or "")))
                sec_num += int(best_s.get("numerator") or 0)
                sec_den += int(best_s.get("denominator") or 0)
                sr_id = str(best_s["report_id"])
                s_ids.append(sr_id)
                sr_pct = round_2((Decimal(best_s["numerator"]) * Decimal("100")) / Decimal(best_s["denominator"])) if best_s.get("denominator") else None
                ev_records[sr_id] = EvidenceRecord(
                    source_id=sr_id,
                    source_type="secondary_report",
                    request_id=req.request_id,
                    campaign_id=req.campaign_id,
                    authority_tier=AuthorityTier.OPERATIONAL_LOG,
                    reported_on=best_s.get("reported_on"),
                    ad_id=aid,
                    scope_id=sid,
                    market=sc.get("region"),
                    measurement_status=MeasurementStatus.CONFIRMED if best_s.get("denominator") else MeasurementStatus.UNAVAILABLE,
                    unit="percent",
                    quoted_fields={"value": sr_pct},
                )

            cand = evaluate_candidate(
                ad_id=aid,
                scope=sc,
                spend_usd=tot_spend,
                outcomes=tot_out if out_status == MeasurementStatus.CONFIRMED else None,
                outcome_status=out_status,
                sec_num=sec_num,
                sec_den=sec_den,
                sec_status=sec_status,
                objective=req.objective,
                operator=req.secondary_operator,
                limit_pct=req.secondary_limit_pct,
                outcome_value_usd=req.outcome_value_usd,
                incentive_cost_usd=req.incentive_cost_usd or Decimal("0"),
                ad_cap_usd=ad_caps.get((aid, sid)),
                source_ids=tuple(s_ids),
            )
            candidates.append(cand)

        if verify_untrusted_inputs:
            validate_untrusted_caller_specs(
                req=req,
                discrete_options=discrete_options,
                experiment_slot_specs=experiment_slot_specs,
                ads=ads,
                scopes=scopes,
                candidates=candidates,
                ad_caps=ad_caps,
            )

        # Invoke ModelAdapter genuinely when configured (or fail if LIVE_GEMINI requested without adapter/key)
        active_adapter = model_adapter or self.model_adapter
        if requested_mode == "LIVE_GEMINI" and (active_adapter is None or active_adapter.mode != "live_gemini"):
            raise ProviderError("LIVE_GEMINI execution requested without a live-configured ModelAdapter.", retryable=False)

        model_payload: dict[str, Any] = {}
        usage_rec: ModelUsageRecord | None = None
        if active_adapter is not None:
            model_prompt = json.dumps(
                {
                    "request_id": req.request_id,
                    "campaign_id": req.campaign_id,
                    "objective": req.objective.value,
                    "budget_usd": str(req.budget_usd),
                    "question": req.question,
                    "secondary_rule": f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
                    "candidate_ads": sorted({c.ad_id for c in candidates}),
                    "active_limits": [str(l.get("reason") or "") for l in active_lims],
                    "brief_excerpt": brief[:400],
                },
                sort_keys=True,
            )
            model_payload, usage_rec = active_adapter.interpret(model_prompt, response_schema=INTERPRETATION_RESPONSE_SCHEMA)
            # Merge conservative semantic flags from structured model interpretation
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

        # Multimodal creative audit & mandatory 10-point exclusion verification
        creative_findings: list[dict[str, Any]] = []
        verified_excluded_keys: set[tuple[str, str]] = set()
        ex_summaries: list[ExclusionSummary] = []
        cand_map = {(c.ad_id, c.scope_id): c for c in candidates}
        requires_silent_audio = bool(
            req_spec.requires_audio_inspection
            and re.search(r"\b(?:silent|soundless|no\s+(?:spoken|voice)|mute)\b", f"{req.question}\n{brief}", re.I)
        )

        # Collect all (ad_id, scope_id) keys relevant in continuous candidates or discrete options
        ad_to_keys: dict[str, list[tuple[str, str]]] = {}
        for k in cand_map:
            ad_to_keys.setdefault(k[0], []).append(k)
        for opt in discrete_options or []:
            for lg in opt.get("legs", []):
                k = (str(lg["ad_id"]), str(lg["scope_id"]))
                if k not in ad_to_keys.get(k[0], []):
                    ad_to_keys.setdefault(k[0], []).append(k)

        # Guardrails spec for optimizer & counterfactuals
        g_specs = [
            GuardrailSpec(grain=gr, operator=req.secondary_operator, limit_pct=req.secondary_limit_pct)
            for gr in req_spec.guardrail_grains
        ]
        if req_spec.per_market_limit_pct is not None:
            g_specs = [
                GuardrailSpec(
                    grain=g.grain,
                    operator=req.secondary_operator,
                    limit_pct=req_spec.per_market_limit_pct if g.grain == GuardrailGrain.MARKET else req.secondary_limit_pct,
                )
                for g in g_specs
            ]

        for aid, ad in sorted(ads.items()):
            mm = self.media_verifier.verify_creative(
                ad_id=aid,
                ad_copy=ad.get("ad_copy"),
                media_paths=ad.get("media_paths") or [],
                crop_top_pct=req_spec.required_crop_top_pct,
                window_ms=None,
                inspect_audio=req_spec.requires_audio_inspection,
            )
            creative_findings.append({
                "ad_id": aid,
                "media_type": mm.media_type,
                "address_state": mm.address_state.value,
                "audio_state": mm.audio_state.value,
                "crop_top_pct": mm.crop_top_pct,
                "scripts": mm.script_diagnostics.get("scripts", []),
                "uncertainties": list(mm.uncertainties),
            })

            # Translate consequential creative findings into EvidenceRecords & Eligibility decisions automatically
            violates_addr = mm.address_state == ObservationState.DETECTED
            violates_audio = requires_silent_audio and mm.audio_state == ObservationState.DETECTED
            incomplete_media = (
                bool(ad.get("media_paths"))
                and (
                    mm.address_state in (ObservationState.UNREADABLE, ObservationState.OCCLUDED, ObservationState.CONFLICTING, ObservationState.INSPECTION_FAILED)
                    or (requires_silent_audio and mm.audio_state in (ObservationState.INSPECTION_FAILED, ObservationState.CONFLICTING))
                )
            )
            if incomplete_media:
                uncertainty_notes.append(f"Media inspection incomplete/conflicting on {aid}: {mm.address_state.value}/{mm.audio_state.value}")

            if violates_addr or violates_audio or incomplete_media:
                ev_id = f"mm_obs_{aid}"
                ev_records[ev_id] = EvidenceRecord(
                    source_id=ev_id,
                    source_type="multimodal_observation",
                    request_id=req.request_id,
                    campaign_id=req.campaign_id,
                    authority_tier=AuthorityTier.OPERATIONAL_LOG,
                    ad_id=aid,
                    measurement_status=MeasurementStatus.UNAVAILABLE if incomplete_media else MeasurementStatus.CONFIRMED,
                    quoted_fields={
                        "address_state": mm.address_state.value,
                        "audio_state": mm.audio_state.value,
                        "details": list(mm.address_details),
                        "crop_top_pct": mm.crop_top_pct,
                    },
                )
                for key_ad, key_sid in sorted(ad_to_keys.get(aid, [])):
                    if exclusion_overrides and (key_ad, key_sid) in exclusion_overrides:
                        continue
                    audit = audit_candidate_exclusion(
                        request_id=req.request_id,
                        ad_id=key_ad,
                        scope_id=key_sid,
                        scope_market=scopes.get(key_sid, {}).get("region"),
                        as_of=req.as_of,
                        cited_records=[ev_records[ev_id]],
                        observation_complete=not incomplete_media,
                        observation_violates_rule=True if (violates_addr or violates_audio) else None,
                        proposed_excluded=True,
                    )
                    if discrete_options:
                        audit = evaluate_exclusion_counterfactual(
                            audit,
                            lambda exclude_it, k=(key_ad, key_sid): (
                                (lambda r: (r.allocations, float(r.objective_value)))(
                                    solve_discrete_milp(
                                        budget_usd=req.budget_usd,
                                        options=discrete_options,
                                        guardrails=g_specs,
                                        objective=req.objective,
                                        scope_caps={sid_s: Decimal(str(sc_s["max_spend_usd"])) for sid_s, sc_s in scopes.items() if sc_s.get("max_spend_usd") is not None},
                                        ad_caps=ad_caps,
                                        incentive_cost_usd=req.incentive_cost_usd or Decimal("0"),
                                        excluded_keys=(verified_excluded_keys | ({k} if exclude_it else set())),
                                    )
                                )
                            ),
                        )
                    elif candidates:
                        audit = evaluate_exclusion_counterfactual(
                            audit,
                            lambda exclude_it, k=(key_ad, key_sid): (
                                (lambda r: (r.allocations, float(r.objective_value)))(
                                    solve_continuous_lp(
                                        req.budget_usd,
                                        candidates,
                                        shared_caps=shared_caps,
                                        objective=req.objective,
                                        excluded_keys=(verified_excluded_keys | ({k} if exclude_it else set())),
                                        guardrails=g_specs,
                                    )
                                )
                            ),
                        )
                    if audit.state == ExclusionState.VERIFIED_EXCLUSION:
                        verified_excluded_keys.add((key_ad, key_sid))
                    ex_summaries.append(
                        ExclusionSummary(
                            ad_id=key_ad,
                            scope_id=key_sid,
                            state=audit.state.value,
                            reason="; ".join(audit.reasons),
                            source_ids=audit.cited_source_ids,
                            changes_optimal_allocation=audit.would_change_optimal_allocation,
                        )
                    )

        for (aid, sid), ov in sorted((exclusion_overrides or {}).items()):
            cited = [ev_records[x] for x in ov.get("source_ids", []) if x in ev_records]
            audit = audit_candidate_exclusion(
                request_id=req.request_id,
                ad_id=aid,
                scope_id=sid,
                scope_market=scopes.get(sid, {}).get("region"),
                as_of=req.as_of,
                cited_records=cited,
                observation_complete=bool(ov.get("observation_complete", True)),
                observation_violates_rule=ov.get("observation_violates_rule"),
                proposed_excluded=True,
            )
            if not discrete_options:
                audit = evaluate_exclusion_counterfactual(
                    audit,
                    lambda exclude_it, k=(aid, sid): (
                        (lambda r: (r.allocations, float(r.objective_value)))(
                            solve_continuous_lp(
                                req.budget_usd,
                                candidates,
                                shared_caps=shared_caps,
                                objective=req.objective,
                                excluded_keys=(verified_excluded_keys | ({k} if exclude_it else set())),
                                guardrails=g_specs,
                            )
                        )
                    ),
                )
            if audit.state == ExclusionState.VERIFIED_EXCLUSION:
                verified_excluded_keys.add((aid, sid))
            ex_summaries.append(
                ExclusionSummary(
                    ad_id=aid,
                    scope_id=sid,
                    state=audit.state.value,
                    reason="; ".join(audit.reasons),
                    source_ids=audit.cited_source_ids,
                    changes_optimal_allocation=audit.would_change_optimal_allocation,
                )
            )

        if discrete_options:
            solver_rep = solve_discrete_milp(
                budget_usd=req.budget_usd,
                options=discrete_options,
                guardrails=g_specs,
                objective=req.objective,
                scope_caps={sid: Decimal(str(sc["max_spend_usd"])) for sid, sc in scopes.items() if sc.get("max_spend_usd") is not None},
                ad_caps=ad_caps,
                incentive_cost_usd=req.incentive_cost_usd or Decimal("0"),
                excluded_keys=verified_excluded_keys,
            )
        else:
            solver_rep = solve_continuous_lp(
                budget_usd=req.budget_usd,
                candidates=candidates,
                shared_caps=shared_caps,
                objective=req.objective,
                excluded_keys=verified_excluded_keys,
                guardrails=g_specs,
            )

        # Build SelectedAllocationEntry list & GuardrailCheckSummary list from winning plan
        sel_entries: list[SelectedAllocationEntry] = []
        guardrail_checks: list[GuardrailCheckSummary] = []

        if discrete_options and solver_rep.selected_option_ids:
            sel_opt_set = set(solver_rep.selected_option_ids)
            chosen_legs = [l for o in discrete_options if o["option_id"] in sel_opt_set for l in o["legs"]]
            for o in discrete_options:
                if o["option_id"] not in sel_opt_set:
                    continue
                for l in o["legs"]:
                    sid = str(l["scope_id"])
                    aid = str(l["ad_id"])
                    sp = Decimal(str(l["spend_usd"]))
                    outs = Decimal(str(l["outcomes"]))
                    sel_entries.append(
                        SelectedAllocationEntry(
                            ad_id=aid,
                            scope_id=sid,
                            market=str(l.get("region") or scopes.get(sid, {}).get("region") or sid),
                            allocation_usd=sp,
                            primary_metric_name=req.objective.value,
                            primary_metric_value=round_2(sp / outs) if outs > 0 else None,
                            primary_unit="USD" if req.objective != Objective.MAX_CONFIRMED_OUTCOMES else "outcomes",
                            primary_status=MeasurementStatus.PROJECTED,
                            expected_outcomes=outs,
                            is_projected=True,
                            option_id=str(o["option_id"]),
                        )
                    )
            for gs in g_specs:
                if gs.grain == GuardrailGrain.ACCOUNT:
                    nm = sum(int(l.get("sec_num", 0)) for l in chosen_legs)
                    dn = sum(int(l.get("sec_den", 0)) for l in chosen_legs)
                    pct = round_2((Decimal(nm) * Decimal("100")) / Decimal(dn)) if dn > 0 else None
                    passes = check_threshold_exact(nm, dn, gs.operator, gs.limit_pct)
                    guardrail_checks.append(GuardrailCheckSummary(gs.grain, "account", req.secondary_metric, nm, dn, pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, passes, True))
                elif gs.grain == GuardrailGrain.MARKET:
                    by_m: dict[str, list[int]] = {}
                    for l in chosen_legs:
                        m = str(l.get("region") or l["scope_id"])
                        by_m.setdefault(m, [0, 0])
                        by_m[m][0] += int(l.get("sec_num", 0))
                        by_m[m][1] += int(l.get("sec_den", 0))
                    for m, (nm, dn) in sorted(by_m.items()):
                        pct = round_2((Decimal(nm) * Decimal("100")) / Decimal(dn)) if dn > 0 else None
                        passes = check_threshold_exact(nm, dn, gs.operator, gs.limit_pct)
                        guardrail_checks.append(GuardrailCheckSummary(gs.grain, m, req.secondary_metric, nm, dn, pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, passes, True))
        else:
            alloc_pairs: list[tuple[CandidateEvaluation, Decimal]] = []
            for a in solver_rep.allocations:
                aid = str(a["ad_variant_id"])
                sid = str(a["scope"]["scope_id"])
                c = cand_map.get((aid, sid))
                sp = Decimal(str(a["allocation_usd"]))
                if c:
                    alloc_pairs.append((c, sp))
                outs = round_2(sp * (c.efficiency_per_dollar or Decimal("0"))) if c and req.objective != Objective.NET_VALUE else Decimal(c.outcomes or 0 if c else 0)
                sel_entries.append(
                    SelectedAllocationEntry(
                        ad_id=aid,
                        scope_id=sid,
                        market=c.market if c else sid,
                        allocation_usd=sp,
                        primary_metric_name=req.objective.value,
                        primary_metric_value=c.primary_value if c else None,
                        primary_unit="USD" if req.objective != Objective.MAX_CONFIRMED_OUTCOMES else "outcomes",
                        primary_status=c.primary_status if c else MeasurementStatus.UNAVAILABLE,
                        expected_outcomes=outs,
                        is_projected=False,
                    )
                )
            for gs in g_specs:
                if gs.grain == GuardrailGrain.AD_SCOPE:
                    for c, _sp in alloc_pairs:
                        guardrail_checks.append(
                            GuardrailCheckSummary(
                                GuardrailGrain.AD_SCOPE,
                                f"({c.ad_id}, {c.scope_id})",
                                req.secondary_metric,
                                c.sec_numerator,
                                c.sec_denominator,
                                c.secondary_pct,
                                gs.operator,
                                gs.limit_pct,
                                c.secondary_status,
                                c.meets_limit,
                                False,
                            )
                        )
                elif gs.grain == GuardrailGrain.ACCOUNT and alloc_pairs:
                    num_d = sum((sp * Decimal(c.sec_numerator) / c.spend_usd for c, sp in alloc_pairs if c.spend_usd > 0), Decimal("0"))
                    den_d = sum((sp * Decimal(c.sec_denominator) / c.spend_usd for c, sp in alloc_pairs if c.spend_usd > 0), Decimal("0"))
                    pct = round_2((num_d * Decimal("100")) / den_d) if den_d > 0 else None
                    passes = (num_d * Decimal("100") <= gs.limit_pct * den_d + Decimal("0.01")) if (den_d > 0 and gs.operator == "<=") else (num_d * Decimal("100") >= gs.limit_pct * den_d if den_d > 0 else None)
                    guardrail_checks.append(
                        GuardrailCheckSummary(gs.grain, "account", req.secondary_metric, int(round(num_d)), int(round(den_d)), pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, passes, True)
                    )
                elif gs.grain == GuardrailGrain.MARKET and alloc_pairs:
                    for mkt in sorted({c.market for c, _ in alloc_pairs}):
                        num_d = sum((sp * Decimal(c.sec_numerator) / c.spend_usd for c, sp in alloc_pairs if c.market == mkt and c.spend_usd > 0), Decimal("0"))
                        den_d = sum((sp * Decimal(c.sec_denominator) / c.spend_usd for c, sp in alloc_pairs if c.market == mkt and c.spend_usd > 0), Decimal("0"))
                        pct = round_2((num_d * Decimal("100")) / den_d) if den_d > 0 else None
                        passes = (num_d * Decimal("100") <= gs.limit_pct * den_d + Decimal("0.01")) if (den_d > 0 and gs.operator == "<=") else (num_d * Decimal("100") >= gs.limit_pct * den_d if den_d > 0 else None)
                        guardrail_checks.append(
                            GuardrailCheckSummary(gs.grain, mkt, req.secondary_metric, int(round(num_d)), int(round(den_d)), pct, gs.operator, gs.limit_pct, MeasurementStatus.PROJECTED, passes, True)
                        )

        # Assess all experiment slots jointly
        slot_assessments: list[ExperimentSlotAssessment] = []
        for s_spec in experiment_slot_specs or []:
            slot_assessments.append(
                assess_experiment_slot(
                    slot_name=str(s_spec["slot_name"]),
                    arm_media_costs_usd=s_spec.get("arm_media_costs_usd", [s_spec.get("fee_usd", 0)]),
                    one_time_setup_fee_usd=s_spec.get("one_time_setup_fee_usd", 0),
                    available_budget_usd=solver_rep.unallocated_budget_usd,
                    required_per_arm=s_spec.get("required_per_arm"),
                    available_per_arm=s_spec.get("available_per_arm"),
                    daily_capacity_per_arm=s_spec.get("daily_capacity_per_arm"),
                    review_days=s_spec.get("review_days"),
                    start_date_iso=s_spec.get("start_date_iso"),
                    deadline_iso=s_spec.get("deadline_iso"),
                )
            )

        # Verify allocation & guardrail claims in typed EvidenceGraph
        claims: list[Claim] = []
        verifs = []
        for ent in sel_entries:
            cl = Claim(
                claim_id=f"alloc_{ent.ad_id}_{ent.scope_id}",
                kind=ClaimKind.ALLOCATION,
                request_id=req.request_id,
                statement=f"Fund ${ent.allocation_usd} on ({ent.ad_id}, {ent.scope_id})",
                target_ad_id=ent.ad_id,
                target_scope_id=ent.scope_id,
                target_market=ent.market,
            )
            cands_recs = [ev_records[sid_r] for sid_r in (cand_map.get((ent.ad_id, ent.scope_id)).source_ids if (ent.ad_id, ent.scope_id) in cand_map else (ent.scope_id, ent.ad_id)) if sid_r in ev_records]
            claims.append(cl)
            verifs.append(verify_claim_entailment(cl, cands_recs, req.as_of))

        prelim_cert = DecisionCertificate(
            request_id=req.request_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            objective=req.objective,
            budget_usd=req.budget_usd,
            selected_allocations=tuple(sel_entries),
            unallocated_budget_usd=solver_rep.unallocated_budget_usd,
            guardrail_checks=tuple(guardrail_checks),
            exclusions=tuple(ex_summaries),
            experiment_slots=tuple(slot_assessments),
            comparisons=(),
            creative_findings=tuple(creative_findings),
            claims=tuple(claims),
            claim_verifications=tuple(verifs),
            disposition=DecisionDisposition.VERIFIED_RECOMMENDATION,
            solver_name=solver_rep.solver_name,
            solver_status=solver_rep.solver_status,
            solver_optimal=solver_rep.optimality_verified,
            uncertainty_notes=tuple(uncertainty_notes),
            provenance={"superseded_ad_limit_ids": superseded_lim_ids},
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
        cert = DecisionCertificate(
            **{
                **prelim_cert.__dict__,
                "disposition": disposition,
                "review_triggers": triggers,
            }
        )
        det_rationale = render_certificate_rationale(cert)
        if custom_rationale is not None:
            r_audit = audit_rationale_against_certificate(custom_rationale, cert)
            if r_audit.valid:
                return cert, custom_rationale
            # Auto-fallback to verified deterministic rationale + append escalation note
            extra_notes = cert.uncertainty_notes + (f"Rejected contradictory custom rationale: {r_audit.contradictions + r_audit.missing_disclosures}",)
            cert = DecisionCertificate(**{**cert.__dict__, "disposition": DecisionDisposition.HUMAN_REVIEW_REQUIRED, "uncertainty_notes": extra_notes})
            return cert, render_certificate_rationale(cert)

        return cert, det_rationale

    def process_batch(
        self,
        items: list[tuple[AnalysisRequest, dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Isolate every request in a batch so one malformed or failing case never aborts healthy siblings."""
        results: list[dict[str, Any]] = []
        for req, kwargs in items:
            try:
                cert, rationale = self.analyze_request(req, **kwargs)
                results.append({"request_id": req.request_id, "status": "ok", "certificate": cert, "rationale": rationale})
            except Exception as exc:
                results.append({
                    "request_id": req.request_id,
                    "status": "failed",
                    "disposition": DecisionDisposition.PROCESSING_FAILED.value,
                    "error": str(exc),
                })
        return results
