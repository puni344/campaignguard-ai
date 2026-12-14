"""Phase 10: Hard uncertainty escalation triggers and empirical calibration metrics (Brier / ECE / Risk-Coverage)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..domain.certificate import DecisionCertificate
from ..domain.types import DecisionDisposition, MeasurementStatus
from ..engines.exclusions import ExclusionState


def evaluate_escalation_triggers(cert: DecisionCertificate, ambiguous_requirements: Iterable[str] = ()) -> tuple[DecisionDisposition, tuple[str, ...]]:
    """Determine final DecisionDisposition strictly via hard safety/evidence triggers (never fake LLM confidence)."""
    triggers: list[str] = []

    if list(ambiguous_requirements):
        triggers.extend(f"Ambiguous requirement: {a}" for a in ambiguous_requirements)

    for cv in cert.claim_verifications:
        if cv.status == "CONFLICTING":
            triggers.append(f"Conflicting evidence on claim {cv.claim_id}: {'; '.join(cv.reasons)}")
        elif cv.status in ("INSUFFICIENT", "UNRELATED"):
            triggers.append(f"Unverified claim {cv.claim_id} ({cv.status}): {'; '.join(cv.reasons)}")

    for ex in cert.exclusions:
        if ex.state in (ExclusionState.REVIEW_REQUIRED.value, ExclusionState.CONFLICTING_EVIDENCE.value):
            triggers.append(f"Exclusion conflict/sensitivity for ({ex.ad_id}, {ex.scope_id}): {ex.reason}")
        elif ex.state == ExclusionState.INSUFFICIENT_EVIDENCE.value and ex.changes_optimal_allocation:
            triggers.append(f"Material unverified exclusion for ({ex.ad_id}, {ex.scope_id}) alters optimal allocation.")

    for slot in cert.experiment_slots:
        if slot.joint_feasible is None:
            triggers.append(f"Unknown experiment slot feasibility for '{slot.slot_name}'.")

    for g in cert.guardrail_checks:
        if g.passes is False:
            triggers.append(f"Guardrail failure on {g.grain.value}:{g.target_label}.")
        elif g.status in (MeasurementStatus.PENDING, MeasurementStatus.UNAVAILABLE) and g.passes is None:
            triggers.append(f"Guardrail metric unresolved ({g.status.value}) on {g.grain.value}:{g.target_label}.")

    for note in cert.uncertainty_notes:
        if note.startswith("Manual review exception"):
            triggers.append(note)
        elif note.startswith("Subset-restricted search"):
            triggers.append(note)

    if not cert.budget_conserved:
        triggers.append(f"Budget conservation violation: allocated={cert.total_allocated_usd} + unalloc={cert.unallocated_budget_usd} != {cert.budget_usd}.")

    # Determine final disposition without inflating partial verification
    if any("Budget conservation violation" in t or "Guardrail failure" in t or "Conflicting evidence" in t or "alters optimal" in t or "Exclusion conflict" in t for t in triggers):
        return DecisionDisposition.HUMAN_REVIEW_REQUIRED, tuple(triggers)
    if triggers:
        if any(
            "Unverified claim" in t
            or "Unresolved" in t.lower()
            or "Unknown experiment" in t
            or "Ambiguous" in t
            or "unresolved" in t.lower()
            or "Manual review exception" in t
            or "Subset-restricted search" in t
            for t in triggers
        ):
            return DecisionDisposition.INSUFFICIENT_EVIDENCE if not cert.selected_allocations else DecisionDisposition.RECOMMENDATION_WITH_LIMITATIONS, tuple(triggers)
    if not cert.selected_allocations and cert.solver_status in ("INFEASIBLE", "NO_ELIGIBLE_CANDIDATES", "NO_ELIGIBLE_OPTIONS"):
        return DecisionDisposition.NO_FEASIBLE_ALLOCATION, tuple(triggers)
    return DecisionDisposition.VERIFIED_RECOMMENDATION, ()


@dataclass(frozen=True)
class CalibrationSummary:
    sample_size: int
    brier_score: float | None
    expected_calibration_error: float | None
    note: str


def compute_calibration_metrics(
    predictions: list[tuple[float, int]],
    num_bins: int = 10,
) -> CalibrationSummary:
    """Compute Brier score and ECE strictly from independently labeled outcomes (min N >= 20)."""
    n = len(predictions)
    if n < 20:
        return CalibrationSummary(
            sample_size=n,
            brier_score=None,
            expected_calibration_error=None,
            note=f"INSUFFICIENT_LABELED_DATA (n={n} < 20): threshold 0.90 is not empirically justified.",
        )
    brier = sum((float(p) - int(y)) ** 2 for p, y in predictions) / n
    ece = 0.0
    for b in range(num_bins):
        lo, hi = b / num_bins, (b + 1) / num_bins
        bucket = [(p, y) for p, y in predictions if (lo <= p < hi) or (b == num_bins - 1 and p == 1.0)]
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return CalibrationSummary(
        sample_size=n,
        brier_score=round(brier, 6),
        expected_calibration_error=round(ece, 6),
        note="Computed empirically over independent labeled evaluation outcomes.",
    )
