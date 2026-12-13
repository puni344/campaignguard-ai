"""Exact Decimal metric engine and cross-product guardrail threshold evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

from ..domain.types import MeasurementStatus, Objective


def round_2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)


def check_threshold_exact(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: Decimal,
) -> bool | None:
    """Exact cross-product comparison avoiding float rounding drift."""
    if denominator <= 0:
        return None
    lhs = Decimal(numerator) * Decimal("100")
    rhs = limit_pct * Decimal(denominator)
    if operator == "<=":
        return lhs <= rhs
    if operator == ">=":
        return lhs >= rhs
    raise ValueError(f"Unsupported operator: {operator!r}")


@dataclass(frozen=True)
class CandidateEvaluation:
    ad_id: str
    scope_id: str
    market: str
    eligible_scope: bool
    spend_usd: Decimal
    outcomes: int | None
    primary_value: Decimal | None
    primary_status: MeasurementStatus
    efficiency_per_dollar: Decimal | None
    sec_numerator: int
    sec_denominator: int
    secondary_pct: Decimal | None
    secondary_status: MeasurementStatus
    meets_limit: bool | None
    scope_cap_usd: Decimal | None
    ad_cap_usd: Decimal | None
    source_ids: tuple[str, ...]
    outcome_value_usd: Decimal | None = None
    incentive_cost_usd: Decimal = Decimal("0")


def evaluate_candidate(
    ad_id: str,
    scope: dict[str, Any],
    spend_usd: Decimal,
    outcomes: int | None,
    outcome_status: MeasurementStatus,
    sec_num: int,
    sec_den: int,
    sec_status: MeasurementStatus,
    objective: Objective,
    operator: str,
    limit_pct: Decimal,
    outcome_value_usd: Decimal | None = None,
    incentive_cost_usd: Decimal = Decimal("0"),
    ad_cap_usd: Decimal | None = None,
    source_ids: tuple[str, ...] = (),
) -> CandidateEvaluation:
    """Compute exact primary & secondary metrics for an (ad, scope) candidate."""
    eligible = int(scope.get("eligible", 0)) == 1
    scope_cap = Decimal(str(scope["max_spend_usd"])) if scope.get("max_spend_usd") is not None else None
    sec_pct = round_2((Decimal(sec_num) * Decimal("100")) / Decimal(sec_den)) if sec_den > 0 else None
    meets = check_threshold_exact(sec_num, sec_den, operator, limit_pct) if sec_status == MeasurementStatus.CONFIRMED else None

    primary_val: Decimal | None = None
    eff: Decimal | None = None
    if outcome_status == MeasurementStatus.CONFIRMED and outcomes is not None and spend_usd > 0:
        if objective == Objective.COST_PER_OUTCOME and outcomes > 0:
            primary_val = round_2(spend_usd / Decimal(outcomes))
            eff = Decimal(outcomes) / spend_usd
        elif objective == Objective.MAX_CONFIRMED_OUTCOMES:
            primary_val = Decimal(outcomes)
            eff = Decimal(outcomes) / spend_usd
        elif objective == Objective.NET_VALUE and outcome_value_usd is not None:
            net_unit = outcome_value_usd - incentive_cost_usd
            net_val = Decimal(outcomes) * net_unit - spend_usd
            primary_val = round_2(net_val)
            eff = net_val / spend_usd

    return CandidateEvaluation(
        ad_id=ad_id,
        scope_id=str(scope["scope_id"]),
        market=str(scope.get("region") or scope.get("country") or scope["scope_id"]),
        eligible_scope=eligible,
        spend_usd=spend_usd,
        outcomes=outcomes,
        primary_value=primary_val,
        primary_status=outcome_status,
        efficiency_per_dollar=eff,
        sec_numerator=sec_num,
        sec_denominator=sec_den,
        secondary_pct=sec_pct,
        secondary_status=sec_status,
        meets_limit=meets,
        scope_cap_usd=scope_cap,
        ad_cap_usd=ad_cap_usd,
        source_ids=source_ids,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )
