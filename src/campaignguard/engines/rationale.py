"""Phase 3: Deterministic rationale renderer from DecisionCertificate + anti-contradiction post-validator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from ..domain.certificate import DecisionCertificate
from ..domain.types import DecisionDisposition


@dataclass(frozen=True)
class RationaleAuditResult:
    valid: bool
    contradictions: tuple[str, ...]
    missing_disclosures: tuple[str, ...]


def _d_norm(val: Decimal | str | float | int) -> str:
    d = Decimal(str(val))
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def render_certificate_rationale(cert: DecisionCertificate) -> str:
    """Render an unambiguous, verifiable explanation strictly from the canonical DecisionCertificate."""
    parts: list[str] = []

    if cert.selected_allocations:
        alloc_strs = [
            f"${_d_norm(a.allocation_usd)} on {a.ad_id} in {a.market} ({a.scope_id})"
            + (f" via {a.option_id}" if a.option_id else "")
            + (f" [projected {a.expected_outcomes} outcomes]" if a.is_projected else "")
            for a in cert.selected_allocations
        ]
        parts.append(
            f"Recommended allocation (${_d_norm(cert.total_allocated_usd)} of ${_d_norm(cert.budget_usd)} budget, "
            f"${_d_norm(cert.unallocated_budget_usd)} unallocated): " + "; ".join(alloc_strs) + "."
        )
    else:
        parts.append(
            f"No feasible verified allocation recommended (${_d_norm(cert.unallocated_budget_usd)} of ${_d_norm(cert.budget_usd)} remains unallocated)."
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
                f"Experiment slot '{slot.slot_name}' (${_d_norm(slot.fee_usd)} <= ${_d_norm(slot.available_budget_usd)}, "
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
    r"\b(?:do\s+not\s+|cannot\s+|never\s+|will\s+not\s+|not\s+)?(?:we\s+)?(?:book|fund|select|recommend|choose|run|approve|allocate|deploy)\s+(?:the\s+)?(.+)",
    re.IGNORECASE,
)


def audit_rationale_against_certificate(rationale: str, cert: DecisionCertificate) -> RationaleAuditResult:
    """Verify any free-text or LLM-edited rationale does not contradict the canonical DecisionCertificate."""
    contradictions: list[str] = []
    missing_disclosures: list[str] = []
    rl = rationale.lower()

    selected_ads = {a.ad_id.lower() for a in cert.selected_allocations}
    ad_spend_map: dict[str, set[str]] = {}
    for a in cert.selected_allocations:
        ad_spend_map.setdefault(a.ad_id.lower(), set()).add(_d_norm(a.allocation_usd))
    selected_spends = {_d_norm(a.allocation_usd) for a in cert.selected_allocations}
    tot_norm = _d_norm(cert.total_allocated_usd)
    bud_norm = _d_norm(cert.budget_usd)
    un_norm = _d_norm(cert.unallocated_budget_usd)
    excluded_ads = {ex.ad_id.lower() for ex in cert.exclusions if ex.state == "VERIFIED_EXCLUSION"}

    # Split at true sentence boundaries (not inside decimal figures like $42.99), then clauses
    for sent in re.split(r"(?<=[!?])\s+|(?<!\d)\.(?!\d)\s*|\n+", rl):
        for clause_raw in re.split(r"[;]|,\s+(?=(?:we|allocate|book|fund|select|recommend|choose|deploy|do\s+not|cannot)\b)", sent):
            clause_str = clause_raw.strip()
            if not clause_str:
                continue
            m = _RECOMMEND_VERB_RE.search(clause_str)
            if not m:
                continue
            full_hit = m.group(0).lower()
            if re.match(r"^(?:do\s+not|cannot|never|will\s+not|not)\b", full_hit):
                continue
            clause = m.group(1)

            for ex_ad in excluded_ads:
                if ex_ad in clause and ex_ad not in selected_ads:
                    contradictions.append(f"Rationale endorses excluded ad {ex_ad!r}: {full_hit!r}")
            for slot in cert.experiment_slots:
                if slot.slot_name.lower() in clause and slot.joint_feasible is not True:
                    contradictions.append(
                        f"Rationale recommends infeasible/unknown experiment slot {slot.slot_name!r}: {full_hit!r}"
                    )

            # Dollar checks inside positive endorsement clause (ignoring decimal truncation)
            for dollar_m in re.finditer(r"\$(\d+(?:\.\d+)?)", clause):
                amt_norm = _d_norm(dollar_m.group(1))
                post = clause[dollar_m.end():dollar_m.end() + 24]
                if amt_norm == un_norm and any(w in post for w in ("unallocated", "remaining", "residual", "left")):
                    continue
                is_budget_mention = amt_norm == bud_norm and any(w in post for w in ("budget", "available"))
                is_feas_slot = any(s.joint_feasible is True and _d_norm(s.fee_usd) == amt_norm for s in cert.experiment_slots)
                if is_feas_slot or is_budget_mention:
                    continue

                if not cert.selected_allocations:
                    if amt_norm != un_norm:
                        contradictions.append(f"Rationale endorses spend ${dollar_m.group(1)} when zero allocations are selected.")
                elif amt_norm not in selected_spends and amt_norm != tot_norm:
                    contradictions.append(
                        f"Rationale endorses spend ${dollar_m.group(1)} not in selected allocations {sorted(selected_spends)}"
                    )
                elif amt_norm in selected_spends:
                    # Check per-ad binding strictly within this amount's own subclause (stopping before any next $ figure)
                    nxt = clause.find("$", dollar_m.end())
                    seg_end = nxt if nxt != -1 else dollar_m.end() + 45
                    near_ads = [aid for aid in selected_ads if re.search(rf"\b{re.escape(aid)}\b", clause[dollar_m.start():seg_end])]
                    for aid in near_ads:
                        if amt_norm not in ad_spend_map.get(aid, set()) and amt_norm != tot_norm:
                            contradictions.append(
                                f"Rationale pairs spend ${amt_norm} with {aid}, contradicting actual allocation {sorted(ad_spend_map.get(aid, set()))}."
                            )

    # Check total allocated disclosure numerically ($50 matches Decimal('50.0') or $50.0)
    if cert.selected_allocations:
        dollar_vals = {_d_norm(dm.group(1)) for dm in re.finditer(r"\$(\d+(?:\.\d+)?)", rationale)}
        if tot_norm not in dollar_vals:
            missing_disclosures.append(f"Missing total allocated amount ${tot_norm}")

    if any(a.is_projected for a in cert.selected_allocations) or any(g.is_projected for g in cert.guardrail_checks):
        if "project" not in rl and "forecast" not in rl and "estimate" not in rl and "expected" not in rl:
            missing_disclosures.append("Projected outcome or guardrail count is not explicitly labeled as projected.")

    if cert.disposition != DecisionDisposition.VERIFIED_RECOMMENDATION:
        if not any(tok in rl for tok in (cert.disposition.value.lower(), "infeasible", "review", "uncertain", "insufficient", "limitation")):
            missing_disclosures.append(f"Disposition {cert.disposition.value} not disclosed in rationale.")

    return RationaleAuditResult(
        valid=not contradictions and not missing_disclosures,
        contradictions=tuple(contradictions),
        missing_disclosures=tuple(missing_disclosures),
    )
