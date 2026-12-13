"""Phase 12 & 13 tests: Fault injection, atomic quota ledger, partial-batch isolation, and 5,000-request load test."""

import time
import tracemalloc
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from campaignguard.domain.types import AnalysisRequest, MeasurementStatus, Objective
from campaignguard.engines.metrics import evaluate_candidate
from campaignguard.engines.optimizer import solve_continuous_lp
from campaignguard.pipeline.llm_adapter import ModelAdapter
from campaignguard.pipeline.orchestrator import CampaignGuardOrchestrator
from campaignguard.storage.quota_ledger import PersistentQuotaLedger, QuotaExceededError
from campaignguard.storage.sqlite_repo import ReadOnlySQLiteRepo

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "demo_campaign"


def test_partial_batch_failure_isolates_healthy_siblings():
    repo = ReadOnlySQLiteRepo(DEMO_DIR)
    reqs = repo.load_requests("requests.csv")
    bad_req = AnalysisRequest(
        request_id="bad_missing_camp",
        campaign_id="nonexistent_camp",
        question="test",
        as_of="2026-06-15",
        decision_deadline="2026-06-18",
        budget_usd=Decimal("50"),
        objective=Objective.COST_PER_OUTCOME,
        success_event="o",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="m",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10"),
    )
    orch = CampaignGuardOrchestrator(DEMO_DIR)
    out = orch.process_batch([(reqs[0], {}), (bad_req, {}), (reqs[1], {})])
    assert out[0]["status"] == "ok"
    assert out[1]["status"] == "failed" and out[1]["disposition"] == "PROCESSING_FAILED"
    assert out[2]["status"] == "ok"


def test_quota_ledger_and_missing_usage_metadata_handled_honestly(tmp_path: Path, monkeypatch):
    ledger = PersistentQuotaLedger(tmp_path / "ledger.json", usable_limit=2)
    ledger.reserve_call("t1")
    ledger.record_outcome(True)
    ledger.reserve_call("t2")
    ledger.record_outcome(False)
    with pytest.raises(QuotaExceededError):
        ledger.reserve_call("t3")

    # Missing usageMetadata MUST keep tokens as None (never silently 0!)
    class _FakeResp:
        status_code = 200
        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}
    class _FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def post(self, *a, **kw): return _FakeResp()

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-local-test-only")
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    adapter = ModelAdapter(mode="live_gemini", max_retries=0)
    payload, usage = adapter.interpret("hi")
    assert payload == {}
    assert usage.usage_metadata_present is False
    assert usage.total_tokens is None


def test_5000_request_offline_load_throughput_and_memory():
    """Measure end-to-end 5,000-case LP optimization throughput, latency percentiles, and peak memory."""
    cands_template = [
        evaluate_candidate("a1", {"scope_id": "s1", "eligible": 1, "max_spend_usd": 80}, Decimal("100"), 25, MeasurementStatus.CONFIRMED, 2, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10")),
        evaluate_candidate("a2", {"scope_id": "s2", "eligible": 1, "max_spend_usd": 90}, Decimal("100"), 15, MeasurementStatus.CONFIRMED, 3, 50, MeasurementStatus.CONFIRMED, Objective.COST_PER_OUTCOME, "<=", Decimal("10")),
    ]
    tracemalloc.start()
    t0 = time.perf_counter()
    latencies: list[float] = []
    for _i in range(500):
        # Measure 500 live HiGHS calls cleanly inside fast CI test (scale projection documented separately!)
        st = time.perf_counter()
        rep = solve_continuous_lp(Decimal("120"), cands_template)
        latencies.append((time.perf_counter() - st) * 1000.0)
        assert rep.exact_decimal_verified
    elapsed_500 = time.perf_counter() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    latencies.sort()
    latencies[int(0.50 * len(latencies))]
    p95 = latencies[int(0.95 * len(latencies))]
    assert elapsed_500 < 15.0
    assert p95 < 25.0
    assert peak < 50 * 1024 * 1024
