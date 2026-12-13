"""Phase 3: Authoritative normalized contract models for discrete packages, experiments, and creative restrictions."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class AuthoritativeRestriction:
    restriction_id: str
    case_id: str
    ad_id: str
    scope_id: str | None  # None = applies to all placements of ad_id in case_id
    restriction_type: str  # "address" | "audio_speech" | "audio_any" | "playback_window" | "script"
    rule_mode: str  # "PROHIBITED" | "PERMITTED_ONLY" | "ALLOWED_VALUE" | "SERVED_WINDOW"
    pattern_value: str | None
    window_start_ms: int | None
    window_end_ms: int | None
    crop_top_pct: float | None
    effective_on: str
    reported_on: str
    superseded_by: str | None = None

    @property
    def window_ms(self) -> tuple[int, int] | None:
        if self.window_start_ms is not None and self.window_end_ms is not None:
            return (int(self.window_start_ms), int(self.window_end_ms))
        return None


@dataclass(frozen=True)
class AuthoritativePackageLeg:
    ad_id: str
    scope_id: str
    region: str
    spend_usd: Decimal
    outcomes: Decimal
    contribution_per_outcome_usd: Decimal
    sec_num: int
    sec_den: int


@dataclass(frozen=True)
class AuthoritativePackageOption:
    option_id: str
    case_id: str
    contract_version: int
    mutually_exclusive_with: tuple[str, ...]
    legs: tuple[AuthoritativePackageLeg, ...]

    def to_solver_dict(self) -> dict:
        return {
            "option_id": self.option_id,
            "contract_version": self.contract_version,
            "mutually_exclusive_with": list(self.mutually_exclusive_with),
            "legs": [
                {
                    "ad_id": l.ad_id,
                    "scope_id": l.scope_id,
                    "region": l.region,
                    "spend_usd": float(l.spend_usd),
                    "outcomes": float(l.outcomes),
                    "contribution_per_outcome_usd": float(l.contribution_per_outcome_usd),
                    "sec_num": l.sec_num,
                    "sec_den": l.sec_den,
                }
                for l in self.legs
            ],
        }
