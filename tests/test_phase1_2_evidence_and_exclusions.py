"""Phase 1 & 2 tests: non-finite guards, typed evidence-claim entailment, and 10-point ExclusionAuditor."""

from decimal import Decimal

import pytest

from campaignguard.domain.evidence import (
    Claim,
    ClaimKind,
    EvidenceRecord,
    EvidenceRelation,
    evaluate_evidence_relation,
    verify_claim_entailment,
)
from campaignguard.domain.types import (
    AuthorityTier,
    MeasurementStatus,
    parse_finite_decimal,
    parse_nonbool_int,
)
from campaignguard.engines.exclusions import (
    ExclusionState,
    audit_candidate_exclusion,
    evaluate_exclusion_counterfactual,
)


def test_numeric_boundary_rejects_nan_inf_and_bools():
    for bad in ("NaN", float("nan"), float("inf"), float("-inf"), True, False, None, ""):
        with pytest.raises(ValueError):
            parse_finite_decimal(bad, "budget")
    with pytest.raises(ValueError):
        parse_nonbool_int(True, "count")
    with pytest.raises(ValueError):
        parse_nonbool_int(12.5, "count")
    assert parse_finite_decimal("0.1") + parse_finite_decimal("0.2") == Decimal("0.3")


def test_wrong_ad_wrong_scope_superseded_and_future_citations_rejected():
    rec_wrong_ad = EvidenceRecord(
        source_id="lim_adA",
        source_type="ad_limit",
        request_id="req_1",
        campaign_id="camp_1",
        authority_tier=AuthorityTier.SIGNED_AUDIT,
        effective_on="2026-06-01",
        reported_on="2026-06-01",
        ad_id="ad_A",
        scope_id="sc_1",
    )
    claim_b = Claim(
        claim_id="c1",
        kind=ClaimKind.EXCLUSION,
        request_id="req_1",
        statement="Exclude ad_B in sc_1",
        target_ad_id="ad_B",
        target_scope_id="sc_1",
    )
    edge = evaluate_evidence_relation(claim_b, rec_wrong_ad, "2026-06-15")
    assert edge.relation == EvidenceRelation.UNRELATED

    res = verify_claim_entailment(claim_b, [rec_wrong_ad], "2026-06-15")
    assert not res.verified
    assert res.status == "UNRELATED"

    rec_superseded = EvidenceRecord(
        source_id="lim_old",
        source_type="ad_limit",
        request_id="req_1",
        campaign_id="camp_1",
        authority_tier=AuthorityTier.PRELIMINARY_SPEC,
        superseded=True,
        ad_id="ad_B",
        scope_id="sc_1",
    )
    assert evaluate_evidence_relation(claim_b, rec_superseded, "2026-06-15").relation == EvidenceRelation.UNRELATED

    rec_future = EvidenceRecord(
        source_id="out_fut",
        source_type="outcome_report",
        request_id="req_1",
        campaign_id="camp_1",
        authority_tier=AuthorityTier.SIGNED_RECONCILIATION,
        reported_on="2026-06-20",
        ad_id="ad_B",
        scope_id="sc_1",
    )
    assert evaluate_evidence_relation(claim_b, rec_future, "2026-06-15").relation == EvidenceRelation.UNRELATED


def test_exclusion_auditor_and_counterfactual_escalation():
    good_rec = EvidenceRecord(
        source_id="lim_1",
        source_type="ad_limit",
        request_id="req_1",
        campaign_id="camp_1",
        authority_tier=AuthorityTier.SIGNED_AUDIT,
        effective_on="2026-06-01",
        ad_id="ad_1",
        scope_id="sc_1",
        measurement_status=MeasurementStatus.CONFIRMED,
    )
    ok = audit_candidate_exclusion("req_1", "ad_1", "sc_1", "US", "2026-06-10", [good_rec], True, True)
    assert ok.state == ExclusionState.VERIFIED_EXCLUSION

    # Incomplete visual observation cannot justify verified exclusion -> INSUFFICIENT_EVIDENCE -> REVIEW_REQUIRED if impactful!
    uncertain = audit_candidate_exclusion("req_1", "ad_1", "sc_1", "US", "2026-06-10", [good_rec], False, None)
    assert uncertain.state == ExclusionState.INSUFFICIENT_EVIDENCE
    sens = evaluate_exclusion_counterfactual(uncertain, lambda excl: ([{"ad": "a2"}] if excl else [{"ad": "ad_1"}], 10.0 if excl else 25.0))
    assert sens.would_change_optimal_allocation is True
    assert sens.state == ExclusionState.REVIEW_REQUIRED

    # Compliant observation contradicts exclusion
    conf = audit_candidate_exclusion("req_1", "ad_1", "sc_1", "US", "2026-06-10", [good_rec], True, False)
    assert conf.state == ExclusionState.CONFLICTING_EVIDENCE
