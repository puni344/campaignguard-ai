"""Phase 4 & 8: Semantic judge response contract catching prose-vs-boolean contradictions (case_477 class)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class JudgeAdjudication:
    consistent: bool
    resolved_verdict: str  # "PASS" | "FAIL" | "REVIEW_REQUIRED" | "INVALID_JUDGE_PAYLOAD"
    reason: str


_AFFIRMING_RE = re.compile(
    r"\b(?:allocation\s+is\s+correct|math\s+is\s+exact|correctly\s+allocated|satisfied\s+all\s+constraints|valid\s+and\s+optimal)\b",
    re.IGNORECASE,
)
_REJECTING_RE = re.compile(
    r"\b(?:contradicts|infeasible|wrong\s+option|violates|unsupported|error|mismatch|missing\s+required)\b",
    re.IGNORECASE,
)


def audit_judge_payload(payload: Any, judge_prose: str = "") -> JudgeAdjudication:
    """Validate strict schema AND catch contradictions between semantic_pass boolean and judge rationale."""
    if not isinstance(payload, dict):
        return JudgeAdjudication(False, "INVALID_JUDGE_PAYLOAD", "Judge payload is not a dict.")
    sp = payload.get("semantic_pass")
    score = payload.get("entailment_score_0_to_5")
    issues = payload.get("issues")
    unresolved = payload.get("unresolved_claims")
    if not isinstance(sp, bool) or isinstance(score, bool) or not isinstance(score, int) or not (0 <= score <= 5):
        return JudgeAdjudication(False, "INVALID_JUDGE_PAYLOAD", f"Invalid judge types: pass={sp!r}, score={score!r}")
    if not isinstance(issues, list) or not isinstance(unresolved, list):
        return JudgeAdjudication(False, "INVALID_JUDGE_PAYLOAD", "Judge issues/unresolved_claims must be lists.")

    prose = f"{judge_prose} " + " ".join(str(x) for x in issues)
    affirming = bool(_AFFIRMING_RE.search(prose))
    rejecting = bool(_REJECTING_RE.search(prose))

    # Case 477 archetype: boolean=False, score>=4 or affirming prose without clear failure explanation
    if sp is False and (affirming and not rejecting):
        return JudgeAdjudication(
            consistent=False,
            resolved_verdict="REVIEW_REQUIRED",
            reason="Contradictory semantic judge: boolean=False while written assessment affirms decision.",
        )
    if sp is False and score == 5 and len(issues) == 0:
        return JudgeAdjudication(
            consistent=False,
            resolved_verdict="REVIEW_REQUIRED",
            reason="Contradictory semantic judge: boolean=False with 5/5 score and zero issues.",
        )
    # Inverse contradiction: boolean=True while issues/prose report clear defects
    if sp is True and (len(issues) > 0 or rejecting):
        return JudgeAdjudication(
            consistent=False,
            resolved_verdict="REVIEW_REQUIRED",
            reason="Contradictory semantic judge: boolean=True despite reported semantic issues.",
        )

    return JudgeAdjudication(
        consistent=True,
        resolved_verdict="PASS" if sp else "FAIL",
        reason="Judge boolean and written findings are internally consistent.",
    )
