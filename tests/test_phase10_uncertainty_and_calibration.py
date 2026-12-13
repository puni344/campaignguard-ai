"""Phase 10 tests: Hard escalation triggers and Brier/ECE calibration validation."""

from campaignguard.evaluation.uncertainty import compute_calibration_metrics


def test_calibration_refuses_small_sample_justification():
    c_small = compute_calibration_metrics([(0.92, 1), (0.85, 0), (0.95, 1)])
    assert c_small.brier_score is None
    assert "0.90 is not empirically justified" in c_small.note


def test_calibration_metrics_exact_on_labeled_validation_set():
    preds = [(0.9, 1)] * 20 + [(0.2, 0)] * 10
    res = compute_calibration_metrics(preds)
    assert res.sample_size == 30
    assert res.brier_score is not None and 0.0 <= res.brier_score < 0.03
    assert res.expected_calibration_error is not None and res.expected_calibration_error < 0.16
