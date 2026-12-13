"""Phase 14 tests: FastAPI REST API, UI landing page, demo mode, live gate, and human review persistence."""

from fastapi.testclient import TestClient

from campaignguard.api.app import create_app


def test_api_endpoints_and_ui_workflow():
    client = TestClient(create_app())

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "CampaignGuard AI" in r_ui.text

    r_list = client.get("/api/demo/requests")
    assert r_list.status_code == 200
    assert len(r_list.json()["requests"]) == 3

    r_ana = client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "mode": "SIMULATED_OFFLINE"})
    assert r_ana.status_code == 200
    body = r_ana.json()
    assert body["is_simulated"] is True
    assert body["disposition"] == "VERIFIED_RECOMMENDATION"
    assert body["certificate"]["unallocated_budget_usd"] == 20.0

    r_infeas = client.post("/api/analyze", json={"request_id": "demo_crop_and_infeasible_test", "mode": "SIMULATED_OFFLINE"})
    assert r_infeas.status_code == 200
    assert "INFEASIBLE" in r_infeas.json()["rationale"]

    r_rev = client.post("/api/review", json={"request_id": "demo_discrete_guardrail", "decision": "APPROVED", "notes": "Verified bundle."})
    assert r_rev.status_code == 200 and r_rev.json()["total_reviews"] == 1
