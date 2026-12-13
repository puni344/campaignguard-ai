"""Phase 4: Joint all-condition experiment feasibility separating scheduling from creative arms."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

from ..domain.certificate import ExperimentSlotAssessment
from ..domain.types import parse_finite_decimal, parse_nonbool_int


def assess_experiment_slot(
    slot_name: str,
    arm_media_costs_usd: list[Any],
    one_time_setup_fee_usd: Any,
    available_budget_usd: Any,
    required_per_arm: Any | None = None,
    available_per_arm: Any | None = None,
    daily_capacity_per_arm: Any | None = None,
    review_days: Any | None = None,
    start_date_iso: str | None = None,
    deadline_iso: str | None = None,
) -> ExperimentSlotAssessment:
    """Evaluate all feasibility conditions jointly.

    Guarantees:
      - Exact Decimal addition before budget comparison (never float 0.1+0.2 drift).
      - Unknown capacity/dates remain `None` (never promoted to `True`).
      - If ANY single condition fails (budget, enrollment, capacity, or deadline), `joint_feasible` is strictly `False`.
    """
    fee_dec = parse_finite_decimal(one_time_setup_fee_usd, "one_time_setup_fee_usd")
    if fee_dec < 0:
        raise ValueError(f"Negative setup fee: {fee_dec}")
    avail_dec = parse_finite_decimal(available_budget_usd, "available_budget_usd")
    total_cost = fee_dec + sum(parse_finite_decimal(c, "arm_media_cost_usd") for c in arm_media_costs_usd)
    if any(parse_finite_decimal(c, "arm_media_cost_usd") < 0 for c in arm_media_costs_usd):
        raise ValueError("Negative arm media cost")

    failures: list[str] = []
    budget_ok = total_cost <= avail_dec
    if not budget_ok:
        failures.append(f"Experiment cost ${total_cost} exceeds remaining budget ${avail_dec}.")

    req_i = parse_nonbool_int(required_per_arm, "required_per_arm") if required_per_arm is not None else None
    avail_i = parse_nonbool_int(available_per_arm, "available_per_arm") if available_per_arm is not None else None
    cap_i = parse_nonbool_int(daily_capacity_per_arm, "daily_capacity_per_arm") if daily_capacity_per_arm is not None else None
    rev_i = parse_nonbool_int(review_days, "review_days") if review_days is not None else None

    enrollment_ok: bool | None = None
    if req_i is not None and avail_i is not None:
        if req_i <= 0 or avail_i < 0:
            raise ValueError(f"Invalid enrollment numbers req={req_i}, avail={avail_i}")
        enrollment_ok = avail_i >= req_i
        if not enrollment_ok:
            failures.append(f"Enrollment shortfall: {avail_i} available per arm < {req_i} required.")

    delivery_days: int | None = None
    est_readout: str | None = None
    deadline_ok: bool | None = None
    if deadline_iso is not None:
        if cap_i is not None and cap_i <= 0:
            raise ValueError(f"Non-positive daily_capacity_per_arm: {cap_i}")
        if rev_i is not None and rev_i < 0:
            raise ValueError(f"Negative review_days: {rev_i}")
        if start_date_iso and req_i is not None and cap_i is not None and rev_i is not None:
            delivery_days = math.ceil(req_i / cap_i)
            start_d = date.fromisoformat(start_date_iso)
            dl_d = date.fromisoformat(deadline_iso)
            readout_d = start_d + timedelta(days=delivery_days + rev_i)
            est_readout = readout_d.isoformat()
            deadline_ok = readout_d <= dl_d
            if not deadline_ok:
                failures.append(
                    f"Timeline misses deadline: readout {est_readout} ({delivery_days}d delivery + {rev_i}d review) > {deadline_iso}."
                )

    if budget_ok is False or enrollment_ok is False or deadline_ok is False:
        joint: bool | None = False
    elif deadline_iso is not None and (deadline_ok is None or enrollment_ok is None):
        joint = None
    elif required_per_arm is not None and enrollment_ok is None:
        joint = None
    else:
        joint = True

    return ExperimentSlotAssessment(
        slot_name=slot_name,
        fee_usd=total_cost,
        available_budget_usd=avail_dec,
        required_per_arm=req_i,
        available_per_arm=avail_i,
        daily_capacity_per_arm=cap_i,
        start_date_iso=start_date_iso,
        delivery_days=delivery_days,
        review_days=rev_i,
        estimated_readout_iso=est_readout,
        deadline_iso=deadline_iso,
        budget_ok=budget_ok,
        enrollment_ok=enrollment_ok,
        deadline_ok=deadline_ok,
        joint_feasible=joint,
        failure_reasons=tuple(failures),
    )
