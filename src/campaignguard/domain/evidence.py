"""Phase 1: Typed Evidence & Claim Graph eliminating weak citation-ID-only validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any

from .types import AuthorityTier, MeasurementStatus


class EvidenceRelation(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    INSUFFICIENT = "INSUFFICIENT"
    UNRELATED = "UNRELATED"
    UNAVAILABLE = "UNAVAILABLE"


class ClaimKind(str, Enum):
    ALLOCATION = "allocation"
    EXCLUSION = "exclusion"
    PRIMARY_METRIC = "primary_metric"
    SECONDARY_GUARDRAIL = "secondary_guardrail"
    EXPERIMENT_FEASIBILITY = "experiment_feasibility"
    COMPARISON_CAUSAL = "comparison_causal"
    CREATIVE_COMPLIANCE = "creative_compliance"


@dataclass(frozen=True)
class EvidenceRecord:
    """Typed, provenance-tagged atomic evidence item from SQLite, briefs, or media."""

    source_id: str
    source_type: str  # "outcome_report" | "secondary_report" | "ad_limit" | "scope" | "ab_test" | "media_obs" | "brief"
    request_id: str
    campaign_id: str
    authority_tier: AuthorityTier
    effective_on: str | None = None
    reported_on: str | None = None
    superseded: bool = False
    ad_id: str | None = None
    scope_id: str | None = None
    market: str | None = None
    account_wide: bool = False
    is_peer_evidence: bool = False
    measurement_status: MeasurementStatus | None = None
    unit: str | None = None
    quoted_fields: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Claim:
    """Consequential decision claim with explicit target identity and quantitative expectation."""

    claim_id: str
    kind: ClaimKind
    request_id: str
    statement: str
    target_ad_id: str | None = None
    target_scope_id: str | None = None
    target_market: str | None = None
    expected_status: MeasurementStatus | None = None
    expected_unit: str | None = None
    numeric_value: Decimal | None = None
    requires_causal_isolation: bool = False


@dataclass(frozen=True)
class EvidenceEdge:
    claim_id: str
    source_id: str
    relation: EvidenceRelation
    reason: str


@dataclass(frozen=True)
class ClaimVerificationResult:
    claim_id: str
    verified: bool
    status: str  # "ENTAILED" | "CONFLICTING" | "INSUFFICIENT" | "UNRELATED" | "REJECTED"
    edges: list[EvidenceEdge]
    reasons: list[str]


def evaluate_evidence_relation(
    claim: Claim,
    record: EvidenceRecord,
    as_of: str,
) -> EvidenceEdge:
    """Executable predicate determining whether `record` actually supports, contradicts, or is unrelated to `claim`."""
    if record.superseded:
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            f"Record {record.source_id} is superseded and cannot support an active decision.",
        )

    if record.request_id != claim.request_id and not (record.is_peer_evidence and claim.kind == ClaimKind.CREATIVE_COMPLIANCE):
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            f"Cross-request contamination: record belongs to {record.request_id}, claim is {claim.request_id}.",
        )

    if record.reported_on and record.reported_on > as_of:
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            f"Temporal leakage: reported_on={record.reported_on} exceeds cutoff as_of={as_of}.",
        )
    if record.effective_on and record.effective_on > as_of:
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            f"Rule not yet effective: effective_on={record.effective_on} > as_of={as_of}.",
        )

    # Target applicability checks: real evidence on ad_A cannot silently exclude/justify ad_B
    if claim.target_ad_id and record.ad_id and claim.target_ad_id != record.ad_id:
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            f"Wrong ad target: record applies to {record.ad_id}, claim targets {claim.target_ad_id}.",
        )
    if claim.target_scope_id and record.scope_id and claim.target_scope_id != record.scope_id and not record.account_wide:
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            f"Wrong scope target: record applies to {record.scope_id}, claim targets {claim.target_scope_id}.",
        )
    if claim.target_market and record.market and claim.target_market.lower() != record.market.lower() and not record.account_wide:
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            f"Wrong market target: record applies to {record.market}, claim targets {claim.target_market}.",
        )

    if claim.is_peer_check_forbidden if False else False:
        pass
    if record.is_peer_evidence and claim.kind in (ClaimKind.ALLOCATION, ClaimKind.PRIMARY_METRIC, ClaimKind.SECONDARY_GUARDRAIL):
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.UNRELATED,
            "Peer competitor benchmark cannot substitute for client rollout performance.",
        )

    if record.source_type == "scope" and record.quoted_fields.get("eligible") in (0, False):
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.CONTRADICTS,
            f"Scope {record.source_id} is ineligible (eligible=0).",
        )

    if record.measurement_status in (MeasurementStatus.PENDING, MeasurementStatus.UNAVAILABLE):
        if claim.expected_status == MeasurementStatus.CONFIRMED or claim.kind in (
            ClaimKind.ALLOCATION,
            ClaimKind.PRIMARY_METRIC,
            ClaimKind.SECONDARY_GUARDRAIL,
        ):
            return EvidenceEdge(
                claim.claim_id,
                record.source_id,
                EvidenceRelation.INSUFFICIENT,
                f"Record status is {record.measurement_status.value}, cannot establish allocation/confirmed claim.",
            )
        if record.measurement_status == MeasurementStatus.UNAVAILABLE:
            return EvidenceEdge(
                claim.claim_id,
                record.source_id,
                EvidenceRelation.UNAVAILABLE,
                "Underlying measurement is unavailable.",
            )

    if claim.expected_unit and record.unit and claim.expected_unit.lower() != record.unit.lower():
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.CONTRADICTS,
            f"Unit mismatch: expected {claim.expected_unit}, record has {record.unit}.",
        )

    if claim.numeric_value is not None and "value" in record.quoted_fields and record.quoted_fields["value"] is not None:
        rec_val = Decimal(str(record.quoted_fields["value"]))
        if abs(rec_val - claim.numeric_value) > Decimal("0.05"):
            return EvidenceEdge(
                claim.claim_id,
                record.source_id,
                EvidenceRelation.CONTRADICTS,
                f"Numeric contradiction: claim asserts {claim.numeric_value}, record shows {rec_val}.",
            )

    if claim.kind == ClaimKind.EXCLUSION and record.quoted_fields.get("compliant") is True:
        return EvidenceEdge(
            claim.claim_id,
            record.source_id,
            EvidenceRelation.CONTRADICTS,
            f"Record {record.source_id} establishes compliance rather than violation.",
        )

    return EvidenceEdge(
        claim.claim_id,
        record.source_id,
        EvidenceRelation.SUPPORTS,
        f"Record {record.source_id} ({record.source_type}, authority={record.authority_tier.name}) supports claim.",
    )


def verify_claim_entailment(
    claim: Claim,
    cited_records: list[EvidenceRecord],
    as_of: str,
) -> ClaimVerificationResult:
    """Verify that a claim has at least one valid SUPPORTS edge and zero unresolved CONTRADICTS edges."""
    if not cited_records:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            verified=False,
            status="INSUFFICIENT",
            edges=[],
            reasons=["No evidence records cited for consequential claim."],
        )

    edges = [evaluate_evidence_relation(claim, rec, as_of) for rec in cited_records]
    supports = [e for e in edges if e.relation == EvidenceRelation.SUPPORTS]
    contradicts = [e for e in edges if e.relation == EvidenceRelation.CONTRADICTS]
    insufficient = [e for e in edges if e.relation in (EvidenceRelation.INSUFFICIENT, EvidenceRelation.UNAVAILABLE)]

    if contradicts:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            verified=False,
            status="CONFLICTING",
            edges=edges,
            reasons=[e.reason for e in contradicts],
        )
    if supports:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            verified=True,
            status="ENTAILED",
            edges=edges,
            reasons=[e.reason for e in supports],
        )
    if insufficient:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            verified=False,
            status="INSUFFICIENT",
            edges=edges,
            reasons=[e.reason for e in insufficient],
        )
    return ClaimVerificationResult(
        claim_id=claim.claim_id,
        verified=False,
        status="UNRELATED",
        edges=edges,
        reasons=[e.reason for e in edges],
    )
