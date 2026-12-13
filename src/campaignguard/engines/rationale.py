"""Phase 3: Deterministic rationale renderer from DecisionCertificate + anti-contradiction post-validator."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..domain.certificate import DecisionCertificate
from ..domain.types import DecisionDisposition


@dataclass(frozen=True)
class RationaleAuditResult:
    valid: bool
    contradictions: tuple[str, ...]
    missing_disclosures: tuple[str, ...]


def render_certificate_rationale(cert: DecisionCertificate) -> str:
    """Render an unambiguous, verifiable explanation strictly from the canonical DecisionCertificate."""
    parts: list[str] = []

    if cert.selected_allocations:
        alloc_strs = [
            f"${a.allocation_usd} on {a.ad_id} in {a.market} ({a.scope_id})"
            + (f" via {a.option_id}" if a.option_id else "")
            + (f" [projected {a.expected_outcomes} outcomes]" if a.is_projected else "")
            for a in cert.selected_allocations
        ]
        parts.append(
            f"Recommended allocation (${cert.total_allocated_usd} of ${cert.budget_usd} budget, "
            f"${cert.unallocated_budget_usd} unallocated): " + "; ".join(alloc_strs) + "."
        )
    else:
        parts.append(
            f"No feasible verified allocation recommended (${cert.unallocated_budget_usd} of ${cert.budget_usd} remains unallocated)."
        )

    for g in cert.guardrail_checks:
        proj_lbl = "projected " if g.is_projected else ""
        rate_str = f"{g.rate_pct}%" if g.rate_pct is not None else g.status.value
        status_str = "passes" if g.passes is True else ("fails" if g.passes is False else "unknown")
        parts.append(
            f"Guardrail ({g.grain.value}:{g.target_label}): {proj_lbl}{g.metric_name} = "
            f"{g.numerator}/{g.denominator} ({rate_str}) {g.operator} {g.limit_pct}% [{status_str}]."
        )

    for ex in cert.exclusions:
        parts.append(f"Candidate ({ex.ad_id}, {ex.scope_id}) [{ex.state}]: {ex.reason}")

    for slot in cert.experiment_slots:
        if slot.joint_feasible is True:
            parts.append(
                f"Experiment slot '{slot.slot_name}' (${slot.fee_usd} <= ${slot.available_budget_usd}, "
                f"readout={slot.estimated_readout_iso}) satisfies all cost, enrollment, and deadline checks."
            )
        elif slot.joint_feasible is False:
            parts.append(
                f"Experiment slot '{slot.slot_name}' is INFEASIBLE: " + " ".join(slot.failure_reasons)
            )
        else:
            parts.append(f"Experiment slot '{slot.slot_name}' feasibility is UNKNOWN due to incomplete capacity/date inputs.")

    if cert.disposition != DecisionDisposition.VERIFIED_RECOMMENDATION or cert.uncertainty_notes:
        notes = "; ".join(cert.uncertainty_notes or cert.review_triggers or (cert.disposition.value,))
        parts.append(f"Disposition={cert.disposition.value}: {notes}.")

    return " ".join(parts)


_RECOMMEND_VERB_RE = re.compile(
    r"\b(?:we\s+)?(?:book|fund|select|recommend|choose|run|approve)\s+(?:the\s+)?([^.!?]{3,90})",
    re.IGNORECASE,
)


def audit_rationale_against_certificate(rationale: str, cert: DecisionCertificate) -> RationaleAuditResult:
    """Verify any free-text or LLM-edited rationale does not contradict the canonical DecisionCertificate."""
    contradictions: list[str] = []
    missing_disclosures: list[str] = []
    rl = rationale.lower()

    selected_ads = {a.ad_id.lower() for a in cert.selected_allocations}
    {a.option_id.lower() for a in cert.selected_allocations if a.option_id}
    selected_spends = {f"${a.allocation_usd}".lower() for a in cert.selected_allocations}
    excluded_ads = {ex.ad_id.lower() for ex in cert.exclusions if ex.state == "VERIFIED_EXCLUSION"}

    # 1. Catch recommending rejected option / excluded ad / wrong standalone spend (catches case_442 & case_459)
    for m in _RECOMMEND_VERB_RE.finditer(rl):
        clause = m.group(1)
        # Skip explicitly negated verbs ("do not book ...", "cannot recommend ...")
        pre = rl[max(0, m.start() - 20):m.start()]
        if any(neg in pre for neg in ("not ", "never ", "cannot ", "rejected ")):
            continue
        for ex_ad in excluded_ads:
            if ex_ad in clause and ex_ad not in selected_ads:
                contradictions.append(f"Rationale endorses excluded ad {ex_ad!r}: {m.group(0)!r}")
        for slot in cert.experiment_slots:
            if slot.slot_name.lower() in clause and slot.joint_feasible is False:
                contradictions.append(
                    f"Rationale recommends infeasible experiment slot {slot.slot_name!r}: {m.group(0)!r}"
                )
        # Catch "$60 Seattle standalone" endorsed when "$42+$58" bundle was chosen
        for dollar_m in re.finditer(r"\$(\d+(?:\.\d+)?)", clause):
            amt_str = f"${dollar_m.group(1)}"
            post = clause[dollar_m.end():dollar_m.end() + 20]
            if amt_str == f"${cert.unallocated_budget_usd}" and any(w in post for w in ("unallocated", "remaining", "residual", "left")):
                continue
            is_budget_mention = amt_str == f"${cert.budget_usd}" and any(w in post for w in ("budget", "available"))
            if (
                cert.selected_allocations
                and amt_str not in selected_spends
                and amt_str != f"${cert.total_allocated_usd}"
                and not is_budget_mention
                and not any(s.joint_feasible and f"${s.fee_usd}" == amt_str for s in cert.experiment_slots)
            ):
                contradictions.append(f"Rationale endorses spend {amt_str} not in selected allocations {sorted(selected_spends)}")

    # 2. Catch unallocated budget omission when budget > 0 and allocations differ
    if cert.selected_allocations and str(cert.total_allocated_usd) not in rationale:
        missing_disclosures.append(f"Missing total allocated amount ${cert.total_allocated_usd}")

    # 3. Catch projected quantities unlabeled
    if any(a.is_projected for a in cert.selected_allocations) or any(g.is_projected for g in cert.guardrail_checks):
        if "project" not in rl and "forecast" not in rl and "estimate" not in rl and "expected" not in rl:
            missing_disclosures.append("Projected outcome or guardrail count is not explicitly labeled as projected.")

    # 4. Catch missing escalation/uncertainty disclosure
    if cert.disposition != DecisionDisposition.VERIFIED_RECOMMENDATION:
        if not any(tok in rl for tok in (cert.disposition.value.lower(), "infeasible", "review", "uncertain", "insufficient", "limitation")):
            missing_disclosures.append(f"Disposition {cert.disposition.value} not disclosed in rationale.")

    return RationaleAuditResult(
        valid=not contradictions and not missing_disclosures,
        contradictions=tuple(contradictions),
        missing_disclosures=tuple(missing_disclosures),
    )
