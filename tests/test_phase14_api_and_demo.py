"""Phase 14 + Phase 2 Hardened API tests: real ModelAdapter wiring, persistent SQLite review, and trust boundaries."""

import json
import os
import tempfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from campaignguard.api.app import create_app
from campaignguard.pipeline.llm_adapter import ModelAdapter


def test_api_endpoints_persistent_review_and_trust_boundaries():
    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "reviews.sqlite"
        app1 = create_app(review_db_path=db_p)
        client1 = TestClient(app1)

        r_health = client1.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ui = client1.get("/")
        assert r_ui.status_code == 200
        assert "CampaignGuard AI" in r_ui.text

        r_list = client1.get("/api/demo/requests")
        assert r_list.status_code == 200
        assert len(r_list.json()["requests"]) == 3

        r_ana = client1.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "mode": "SIMULATED_OFFLINE"})
        assert r_ana.status_code == 200
        body = r_ana.json()
        assert body["execution_mode"] == "SIMULATED_OFFLINE"
        assert body["is_simulated"] is True
        assert body["disposition"] == "VERIFIED_RECOMMENDATION"
        assert body["certificate"]["unallocated_budget_usd"] == 20.0
        digest = body["certificate_digest"]
        assert len(digest) == 64

        # Submitting review for nonexistent digest/request is rejected (409)
        r_bad_rev = client1.post("/api/review", json={
            "request_id": "NONEXISTENT_REQ",
            "certificate_digest": digest,
            "reviewer": "alice",
            "decision": "APPROVED",
        })
        assert r_bad_rev.status_code == 409

        # Valid persisted review bound to exact certificate_digest
        r_rev = client1.post("/api/review", json={
            "request_id": "demo_discrete_guardrail",
            "certificate_digest": digest,
            "reviewer": "alice",
            "reviewer_role": "marketing_manager",
            "decision": "APPROVED",
            "notes": "Verified bundle.",
        })
        assert r_rev.status_code == 200 and r_rev.json()["total_reviews"] == 1
        assert r_rev.json()["entry"]["auth_mode"] == "UNAUTHENTICATED_LOCAL_DEV"

        # Invalid repeat transition on already-APPROVED digest is rejected (409)
        r_dup = client1.post("/api/review", json={
            "request_id": "demo_discrete_guardrail",
            "certificate_digest": digest,
            "reviewer": "alice",
            "decision": "REJECTED",
        })
        assert r_dup.status_code == 409

        # Instantiate completely separate FastAPI app over same SQLite DB -> review persists!
        app2 = create_app(review_db_path=db_p)
        client2 = TestClient(app2)
        revs_persisted = client2.get("/api/reviews").json()["reviews"]
        assert len(revs_persisted) == 1 and revs_persisted[0]["certificate_digest"] == digest

        # Forged discrete options rejected cleanly (422)
        r_forged = client2.post("/api/analyze", json={
            "request_id": "demo_authority_conflict",
            "discrete_options": [{"option_id": "forged", "legs": [{"ad_id": "forged_ad", "scope_id": "sc_d1_a", "spend_usd": 1, "outcomes": 99999}]}],
        })
        assert r_forged.status_code == 422


def test_api_mocked_http_provider_execution_mode_and_token_auth():
    called = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        called["count"] += 1
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps({
                    "require_pooled_account_guardrail": False,
                    "require_per_market_guardrail": True,
                    "require_proposed_followup": False,
                    "require_creative_audit": False,
                    "require_audio_check": False,
                    "crop_top_pct": None,
                    "risk_flags": [],
                    "summary_note": "Verified per-market constraint.",
                })}]}}],
                "usageMetadata": {"promptTokenCount": 55, "candidatesTokenCount": 25, "totalTokenCount": 80},
            },
        )

    transport = httpx.MockTransport(_handler)
    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "reviews.sqlite"
        app = create_app(
            review_db_path=db_p,
            model_adapter_factory=lambda mode: ModelAdapter(
                mode="live_gemini" if mode == "LIVE_GEMINI" else "deterministic",
                http_client_factory=lambda: httpx.Client(transport=transport),
            ),
        )
        client = TestClient(app)
        res = client.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "mode": "LIVE_GEMINI"})
        assert res.status_code == 200
        body = res.json()
        assert called["count"] == 1
        # Must honestly report MOCKED_PROVIDER rather than impersonating LIVE_GEMINI
        assert body["execution_mode"] == "MOCKED_PROVIDER"
        assert body["is_simulated"] is True
        assert body["execution_telemetry"]["total_tokens"] == 80

        # Verify optional token enforcement on /api/review
        os.environ["CAMPAIGNGUARD_REVIEW_TOKEN"] = "secret_ops_tok"
        try:
            r_unauth = client.post("/api/review", json={
                "request_id": "demo_discrete_guardrail",
                "certificate_digest": body["certificate_digest"],
                "reviewer": "bob",
                "decision": "APPROVED",
            })
            assert r_unauth.status_code == 403
            r_ok = client.post(
                "/api/review",
                headers={"X-Reviewer-Token": "secret_ops_tok"},
                json={
                    "request_id": "demo_discrete_guardrail",
                    "certificate_digest": body["certificate_digest"],
                    "reviewer": "bob",
                    "decision": "APPROVED",
                },
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["entry"]["auth_mode"] == "TOKEN_ENFORCED"
        finally:
            os.environ.pop("CAMPAIGNGUARD_REVIEW_TOKEN", None)
