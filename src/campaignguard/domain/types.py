"""Foundational enums, finite numeric parsers, and request contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any


class Objective(str, Enum):
    COST_PER_OUTCOME = "cost_per_outcome"
    NET_VALUE = "net_value"
    MAX_CONFIRMED_OUTCOMES = "max_confirmed_outcomes"


class MeasurementStatus(str, Enum):
    CONFIRMED = "confirmed"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    PARTIAL_WINDOW = "partial_window"
    PROJECTED = "projected"


class GuardrailGrain(str, Enum):
    AD_SCOPE = "ad_scope"
    MARKET = "market"
    ACCOUNT = "account"


class AuthorityTier(int, Enum):
    """Higher value indicates stronger authority (authority beats recency)."""

    PRELIMINARY_SPEC = 1
    DASHBOARD_EXPORT = 2
    OPERATIONAL_LOG = 3
    SIGNED_AUDIT = 4
    SIGNED_RECONCILIATION = 5


class DecisionDisposition(str, Enum):
    VERIFIED_RECOMMENDATION = "VERIFIED_RECOMMENDATION"
    RECOMMENDATION_WITH_LIMITATIONS = "RECOMMENDATION_WITH_LIMITATIONS"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NO_FEASIBLE_ALLOCATION = "NO_FEASIBLE_ALLOCATION"
    PROCESSING_FAILED = "PROCESSING_FAILED"


def parse_finite_decimal(val: Any, name: str = "value") -> Decimal:
    """Parse finite non-boolean number into Decimal, rejecting NaN, Inf, bool, and None."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Invalid boolean/null {name}: {val!r}")
    if isinstance(val, (int, float)) and not math.isfinite(float(val)):
        raise ValueError(f"Non-finite float {name}: {val!r}")
    try:
        d = val if isinstance(val, Decimal) else Decimal(str(val).strip())
    except InvalidOperation as exc:
        raise ValueError(f"Unparseable decimal {name}: {val!r}") from exc
    if not d.is_finite():
        raise ValueError(f"Non-finite decimal {name}: {val!r}")
    return d


def parse_finite_float(val: Any, name: str = "value") -> float:
    """Parse finite non-boolean float."""
    d = parse_finite_decimal(val, name)
    f = float(d)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite overflow {name}: {val!r}")
    return f


def parse_nonbool_int(val: Any, name: str = "integer") -> int:
    """Reject booleans, floats with fractional parts, None, and non-finite inputs."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Invalid boolean/null {name}: {val!r}")
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Non-integer/non-finite {name}: {val!r}")
        return int(val)
    if isinstance(val, str):
        d = parse_finite_decimal(val, name)
        if d != d.to_integral_value():
            raise ValueError(f"Fractional integer {name}: {val!r}")
        return int(d)
    raise ValueError(f"Unsupported type for {name}: {type(val).__name__}")


@dataclass(frozen=True)
class AnalysisRequest:
    request_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: Decimal
    objective: Objective
    success_event: str
    outcome_value_usd: Decimal | None
    incentive_cost_usd: Decimal | None
    secondary_metric: str
    secondary_operator: str  # "<=" | ">="
    secondary_limit_pct: Decimal

    def __post_init__(self) -> None:
        if not self.request_id or not self.campaign_id or not self.as_of:
            raise ValueError("request_id, campaign_id, and as_of must be non-empty")
        parse_finite_decimal(self.budget_usd, "budget_usd")
        if self.budget_usd < 0:
            raise ValueError(f"Negative budget_usd: {self.budget_usd}")
        if self.secondary_operator not in ("<=", ">="):
            raise ValueError(f"Unsupported operator: {self.secondary_operator!r}")
        parse_finite_decimal(self.secondary_limit_pct, "secondary_limit_pct")
