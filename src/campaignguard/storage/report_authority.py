"""Authority-before-recency resolution for outcome reports, secondary reports, and ad limits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..domain.types import AuthorityTier, MeasurementStatus


@dataclass(frozen=True)
class ResolvedReport:
    report_id: str
    delivery_id: str
    event_or_metric: str
    authority_tier: AuthorityTier
    status: MeasurementStatus
    count: int | None
    numerator: int | None
    denominator: int | None
    reported_on: str
    unit: str
    notes: str


def _outcome_authority_tier(report: dict[str, Any]) -> AuthorityTier:
    defn = f"{report.get('measurement_definition', '')} {report.get('report_type', '')}".lower()
    if "signed" in defn and "reconcil" in defn:
        return AuthorityTier.SIGNED_RECONCILIATION
    if "signed" in defn or "audit" in defn:
        return AuthorityTier.SIGNED_AUDIT
    if "dashboard" in defn or "export" in defn or "preliminary" in defn:
        return AuthorityTier.DASHBOARD_EXPORT
    return AuthorityTier.OPERATIONAL_LOG


def resolve_outcome_for_delivery(
    delivery_id: str,
    outcome_reports: list[dict[str, Any]],
    qualifying_event: str,
    as_of: str,
    prefer_signed: bool = True,
) -> ResolvedReport:
    """Resolve outcome report ranking authority tier before recency, rejecting wrong-event & post-cutoff records."""
    eligible = [
        r for r in outcome_reports
        if r.get("delivery_id") == delivery_id
        and str(r.get("reported_on") or "") <= as_of
        and r.get("stage") == "outcome"
        and r.get("event") == qualifying_event
    ]
    if not eligible:
        return ResolvedReport(
            report_id="NONE",
            delivery_id=delivery_id,
            event_or_metric=qualifying_event,
            authority_tier=AuthorityTier.PRELIMINARY_SPEC,
            status=MeasurementStatus.UNAVAILABLE,
            count=None,
            numerator=None,
            denominator=None,
            reported_on=as_of,
            unit="outcomes",
            notes=f"No qualifying stage='outcome' report matching event={qualifying_event!r} <= {as_of}.",
        )

    def _rank(r: dict[str, Any]) -> tuple[int, str, str]:
        tier = int(_outcome_authority_tier(r)) if prefer_signed else 0
        return (tier, str(r.get("reported_on") or ""), str(r.get("report_id") or ""))

    best = max(eligible, key=_rank)
    tier = _outcome_authority_tier(best)
    cnt = best.get("count")
    if cnt is None:
        status = MeasurementStatus.PENDING
        parsed_cnt: int | None = None
    else:
        status = MeasurementStatus.CONFIRMED
        parsed_cnt = int(cnt)
    return ResolvedReport(
        report_id=str(best["report_id"]),
        delivery_id=delivery_id,
        event_or_metric=qualifying_event,
        authority_tier=tier,
        status=status,
        count=parsed_cnt,
        numerator=None,
        denominator=None,
        reported_on=str(best.get("reported_on") or ""),
        unit="outcomes",
        notes=f"Selected {best['report_id']} (tier={tier.name}, reported_on={best.get('reported_on')}).",
    )


def resolve_ad_limits(
    ad_limits: list[dict[str, Any]],
    as_of: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Separate active effective ad_limits <= as_of from superseded preliminary specs."""
    valid = [
        lim for lim in ad_limits
        if str(lim.get("effective_on") or "") <= as_of and str(lim.get("reported_on") or as_of) <= as_of
    ]
    by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lim in valid:
        key = (str(lim.get("ad_id") or ""), str(lim.get("scope_id") or ""))
        by_scope_ad.setdefault(key, []).append(lim)

    active: list[dict[str, Any]] = []
    superseded_ids: list[str] = []

    def _lim_rank(l: dict[str, Any]) -> tuple[int, str, str]:
        txt = f"{l.get('reason', '')} {l.get('authority', '')}".lower()
        tier = 2 if ("signed" in txt or "final" in txt) else (0 if ("preliminary" in txt or "provisional" in txt) else 1)
        return (tier, str(l.get("effective_on") or ""), str(l.get("limit_id") or ""))

    for _key, grp in by_scope_ad.items():
        ranked = sorted(grp, key=_lim_rank, reverse=True)
        winner = ranked[0]
        active.append(winner)
        for loser in ranked[1:]:
            if loser.get("limit_id"):
                superseded_ids.append(str(loser["limit_id"]))
    return active, superseded_ids
