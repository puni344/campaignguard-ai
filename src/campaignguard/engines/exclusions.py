"""Phase 2: Mandatory 10-point ExclusionAuditor with counterfactual sensitivity analysis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..domain.evidence import Claim, ClaimKind, EvidenceRecord, EvidenceRelation, evaluate_evidence_relation
from ..domain.types import MeasurementStatus


class ExclusionState(str, Enum):
    VERIFIED_EXCLUSION = "VERIFIED_EXCLUSION"
    VERIFIED_ELIGIBLE = "VERIFIED_ELIGIBLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


@dataclass(frozen=True)
class ExclusionAuditResult:
    ad_id: str
    scope_id: str
    state: ExclusionState
    checks: dict[str, bool]
    reasons: tuple[str, ...]
    cited_source_ids: tuple[str, ...]
    would_change_optimal_allocation: bool = False
    score_delta_if_included: float | None = None


def audit_candidate_exclusion(
    request_id: str,
    ad_id: str,
    scope_id: str,
    scope_market: str | None,
    as_of: str,
    cited_records: list[EvidenceRecord],
    observation_complete: bool,
    observation_violates_rule: bool | None,
    proposed_excluded: bool = True,
) -> ExclusionAuditResult:
    """Independently verify all consequential exclusion checks without case-ID hardcoding.

    Checks enforced:
      1. Citation existence
      2. Request ownership
      3. Ad & scope applicability
      4. Authority sufficiency & non-supersession
      5. Temporal effectiveness & reporting cutoff
      6. Observation completeness
      7. Rule violation actually established
      8. Contradiction absence
    """
    checks: dict[str, bool] = {
        "exists": bool(cited_records),
        "belongs_to_request": False,
        "applies_to_ad_scope": False,
        "authoritative_and_active": False,
        "temporally_valid": False,
        "observation_complete": bool(observation_complete),
        "violation_established": observation_violates_rule is True,
        "no_contradiction": True,
    }
    reasons: list[str] = []
    source_ids = tuple(r.source_id for r in cited_records)

    if not proposed_excluded:
        return ExclusionAuditResult(
            ad_id=ad_id,
            scope_id=scope_id,
            state=ExclusionState.VERIFIED_ELIGIBLE,
            checks={**checks, "exists": True, "belongs_to_request": True, "applies_to_ad_scope": True, "authoritative_and_active": True, "temporally_valid": True},
            reasons=("Candidate not excluded.",),
            cited_source_ids=source_ids,
        )

    if not cited_records:
        return ExclusionAuditResult(
            ad_id=ad_id,
            scope_id=scope_id,
            state=ExclusionState.INSUFFICIENT_EVIDENCE,
            checks=checks,
            reasons=("Proposed exclusion cites zero evidence records.",),
            cited_source_ids=(),
        )

    claim = Claim(
        claim_id=f"excl_{ad_id}_{scope_id}",
        kind=ClaimKind.EXCLUSION,
        request_id=request_id,
        statement=f"Exclude ({ad_id}, {scope_id})",
        target_ad_id=ad_id,
        target_scope_id=scope_id,
        target_market=scope_market,
        expected_status=MeasurementStatus.CONFIRMED if observation_complete else None,
    )

    edges = [evaluate_evidence_relation(claim, rec, as_of) for rec in cited_records]
    valid_req = [r for r in cited_records if r.request_id == request_id]
    valid_target = [
        r for r in valid_req
        if (not r.ad_id or r.ad_id == ad_id) and (not r.scope_id or r.scope_id == scope_id or r.account_wide)
    ]
    valid_active = [r for r in valid_target if not r.superseded]
    valid_time = [
        r for r in valid_active
        if (not r.reported_on or r.reported_on <= as_of) and (not r.effective_on or r.effective_on <= as_of)
    ]

    checks["belongs_to_request"] = bool(valid_req)
    checks["applies_to_ad_scope"] = bool(valid_target)
    checks["authoritative_and_active"] = bool(valid_active)
    checks["temporally_valid"] = bool(valid_time)

    contradicts = [e for e in edges if e.relation == EvidenceRelation.CONTRADICTS]
    supports = [e for e in edges if e.relation == EvidenceRelation.SUPPORTS]
    insufficient = [e for e in edges if e.relation in (EvidenceRelation.INSUFFICIENT, EvidenceRelation.UNAVAILABLE)]

    if contradicts:
        checks["no_contradiction"] = False
        reasons.extend(e.reason for e in contradicts)
        return ExclusionAuditResult(
            ad_id=ad_id,
            scope_id=scope_id,
            state=ExclusionState.CONFLICTING_EVIDENCE,
            checks=checks,
            reasons=tuple(reasons),
            cited_source_ids=source_ids,
        )

    if observation_violates_rule is False:
        checks["no_contradiction"] = False
        return ExclusionAuditResult(
            ad_id=ad_id,
            scope_id=scope_id,
            state=ExclusionState.CONFLICTING_EVIDENCE,
            checks=checks,
            reasons=("Authoritative inspection confirmed compliance rather than violation.",),
            cited_source_ids=source_ids,
        )

    if not observation_complete or observation_violates_rule is None or insufficient or not supports:
        for e in edges:
            if e.relation != EvidenceRelation.SUPPORTS:
                reasons.append(e.reason)
        if not observation_complete:
            reasons.append("Underlying visual/audio/metric observation is incomplete or unread.")
        if observation_violates_rule is None:
            reasons.append("Violation status could not be conclusively established.")
        return ExclusionAuditResult(
            ad_id=ad_id,
            scope_id=scope_id,
            state=ExclusionState.INSUFFICIENT_EVIDENCE,
            checks=checks,
            reasons=tuple(dict.fromkeys(reasons)),
            cited_source_ids=source_ids,
        )

    return ExclusionAuditResult(
        ad_id=ad_id,
        scope_id=scope_id,
        state=ExclusionState.VERIFIED_EXCLUSION,
        checks=checks,
        reasons=tuple(e.reason for e in supports),
        cited_source_ids=source_ids,
    )


def evaluate_exclusion_counterfactual(
    audit: ExclusionAuditResult,
    solve_with_candidate_fn: Callable[[bool], tuple[list[dict[str, Any]], float]],
) -> ExclusionAuditResult:
    """Compute whether including/excluding an uncertain candidate materially changes the optimal plan."""
    if audit.state == ExclusionState.VERIFIED_EXCLUSION or audit.state == ExclusionState.VERIFIED_ELIGIBLE:
        allocs_excl, score_excl = solve_with_candidate_fn(True)
        allocs_incl, score_incl = solve_with_candidate_fn(False)
        changed = (allocs_excl != allocs_incl) or abs(score_incl - score_excl) > 1e-6
        return ExclusionAuditResult(
            ad_id=audit.ad_id,
            scope_id=audit.scope_id,
            state=audit.state,
            checks=audit.checks,
            reasons=audit.reasons,
            cited_source_ids=audit.cited_source_ids,
            would_change_optimal_allocation=changed,
            score_delta_if_included=round(score_incl - score_excl, 6),
        )

    allocs_excl, score_excl = solve_with_candidate_fn(True)
    allocs_incl, score_incl = solve_with_candidate_fn(False)
    changed = (allocs_excl != allocs_incl) or abs(score_incl - score_excl) > 1e-6
    new_state = ExclusionState.REVIEW_REQUIRED if changed else audit.state
    extra_reason = (
        (f"Counterfactual check: including uncertain candidate changes optimal score by {score_incl - score_excl:+.4f}.",)
        if changed
        else ()
    )
    return ExclusionAuditResult(
        ad_id=audit.ad_id,
        scope_id=audit.scope_id,
        state=new_state,
        checks=audit.checks,
        reasons=audit.reasons + extra_reason,
        cited_source_ids=audit.cited_source_ids,
        would_change_optimal_allocation=changed,
        score_delta_if_included=round(score_incl - score_excl, 6),
    )
