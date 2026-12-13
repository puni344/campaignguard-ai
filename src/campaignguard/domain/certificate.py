"""Phase 3: Canonical immutable DecisionCertificate uniting allocations, guardrails, feasibility, and rationale."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from .evidence import Claim, ClaimVerificationResult
from .types import DecisionDisposition, GuardrailGrain, MeasurementStatus, Objective


@dataclass(frozen=True)
class SelectedAllocationEntry:
    ad_id: str
    scope_id: str
    market: str
    allocation_usd: Decimal
    primary_metric_name: str
    primary_metric_value: Decimal | None
    primary_unit: str
    primary_status: MeasurementStatus
    expected_outcomes: Decimal
    is_projected: bool = False
    option_id: str | None = None


@dataclass(frozen=True)
class GuardrailCheckSummary:
    grain: GuardrailGrain
    target_label: str  # e.g. "account", "Seattle", "(ad_13, scope_1)"
    metric_name: str
    numerator: int
    denominator: int
    rate_pct: Decimal | None
    operator: str
    limit_pct: Decimal
    status: MeasurementStatus
    passes: bool | None
    is_projected: bool = False


@dataclass(frozen=True)
class ExclusionSummary:
    ad_id: str
    scope_id: str
    state: str  # VERIFIED_EXCLUSION | VERIFIED_ELIGIBLE | INSUFFICIENT_EVIDENCE | CONFLICTING_EVIDENCE | REVIEW_REQUIRED
    reason: str
    source_ids: tuple[str, ...] = ()
    changes_optimal_allocation: bool = False


@dataclass(frozen=True)
class ExperimentSlotAssessment:
    slot_name: str
    fee_usd: Decimal
    available_budget_usd: Decimal
    required_per_arm: int | None
    available_per_arm: int | None
    daily_capacity_per_arm: int | None
    start_date_iso: str | None
    delivery_days: int | None
    review_days: int | None
    estimated_readout_iso: str | None
    deadline_iso: str | None
    budget_ok: bool | None
    enrollment_ok: bool | None
    deadline_ok: bool | None
    joint_feasible: bool | None  # True only if ALL conditions explicitly pass; False if any fail; None if unknown
    failure_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class CreativeComparisonDesign:
    comparison_kind: str  # "analyzed" | "proposed"
    comparison_id: str | None
    arms: tuple[str, ...]
    creative_treatment_changes: tuple[str, ...]
    held_fixed: tuple[str, ...]
    decision_rule: str | None
    finding: str | None
    is_confounded: bool = False
    recommended: bool = False
    rejection_reason: str | None = None


@dataclass(frozen=True)
class DecisionCertificate:
    """Single canonical source of truth from which rationales, API views, and exports are derived."""

    request_id: str
    campaign_id: str
    as_of: str
    objective: Objective
    budget_usd: Decimal
    selected_allocations: tuple[SelectedAllocationEntry, ...]
    unallocated_budget_usd: Decimal
    guardrail_checks: tuple[GuardrailCheckSummary, ...]
    exclusions: tuple[ExclusionSummary, ...]
    experiment_slots: tuple[ExperimentSlotAssessment, ...]
    comparisons: tuple[CreativeComparisonDesign, ...]
    creative_findings: tuple[dict[str, Any], ...]
    claims: tuple[Claim, ...]
    claim_verifications: tuple[ClaimVerificationResult, ...]
    disposition: DecisionDisposition
    solver_name: str
    solver_status: str
    solver_optimal: bool
    uncertainty_notes: tuple[str, ...] = ()
    review_triggers: tuple[str, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def total_allocated_usd(self) -> Decimal:
        return sum((a.allocation_usd for a in self.selected_allocations), Decimal("0"))

    @property
    def budget_conserved(self) -> bool:
        return abs((self.total_allocated_usd + self.unallocated_budget_usd) - self.budget_usd) <= Decimal("0.01")
