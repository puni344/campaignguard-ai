"""Phase 3 Hardened API & Review Tests: server-bound principals, snapshots, stale rejection & contracts."""

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from campaignguard.api.app import create_app
from campaignguard.pipeline.llm_adapter import ModelAdapter


def test_api_authoritative_contracts_snapshots_and_stale_rejection():
    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "reviews.sqlite"
        app1 = create_app(review_db_path=db_p)
        client1 = TestClient(app1)

        r_health = client1.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["local_demo_only"] is True

        # Analyze authoritative discrete package case without sending economics
        r_ana = client1.post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "mode": "SIMULATED_OFFLINE"})
        assert r_ana.status_code == 200
        body = r_ana.json()
        assert body["execution_mode"] == "SIMULATED_OFFLINE"
        assert body["is_simulated"] is True
        assert body["disposition"] == "VERIFIED_RECOMMENDATION"
        assert body["certificate"]["unallocated_budget_usd"] == 20.0
        digest_v1 = body["certificate_digest"]

        # Retrieve full persisted certificate snapshot
        snap_res = client1.get(f"/api/certificates/demo_discrete_guardrail/{digest_v1}")
        assert snap_res.status_code == 200
        assert snap_res.json()["certificate"]["unallocated_budget_usd"] == 20.0

        # Untrusted exclusion_overrides rejected strictly (422)
        r_ex = client1.post("/api/analyze", json={
            "request_id": "demo_authority_conflict",
            "exclusion_overrides": {"ad_cl_1|sc_d1_a": {"source_ids": ["ad_cl_1"], "observation_violates_rule": True}},
        })
        assert r_ex.status_code == 422

        # Plausible forged economics rejected strictly (422)
        r_forged = client1.post("/api/analyze", json={
            "request_id": "demo_authority_conflict",
            "discrete_options": [{"option_id": "forged", "legs": [{"ad_id": "ad_cl_1", "scope_id": "sc_d1_a", "spend_usd": 50, "outcomes": 18}]}],
        })
        assert r_forged.status_code == 422

        # Calling with selected_option_ids selects ONLY subset of authoritative package IDs cleanly
        r_sel = client1.post("/api/analyze", json={
            "request_id": "demo_discrete_guardrail",
            "selected_option_ids": ["seattle_standalone", "boston_standalone"],
        })
        assert r_sel.status_code == 200
        digest_v2 = r_sel.json()["certificate_digest"]
        assert digest_v2 != digest_v1

        # Reviewing superseded digest v1 MUST fail (409)
        r_stale = client1.post("/api/review", json={
            "request_id": "demo_discrete_guardrail",
            "certificate_digest": digest_v1,
            "decision": "APPROVED",
        })
        assert r_stale.status_code == 409

        # Valid review on latest digest_v2 persists across restart
        r_rev = client1.post("/api/review", json={
            "request_id": "demo_discrete_guardrail",
            "certificate_digest": digest_v2,
            "decision": "APPROVED",
            "notes": "Verified v2.",
        })
        assert r_rev.status_code == 200
        assert r_rev.json()["entry"]["auth_mode"] == "LOCAL_DEMO_UNAUTHENTICATED"

        app2 = create_app(review_db_path=db_p)
        client2 = TestClient(app2)
        revs = client2.get("/api/reviews").json()["reviews"]
        assert len(revs) == 1 and revs[0]["certificate_digest"] == digest_v2


def test_server_bound_principal_auth_reads_writes_and_manual_override_invalidation():
    principals = {
        "tok_mgr": {"principal": "alice_mgr", "role": "marketing_manager"},
        "tok_lead": {"principal": "carol_lead", "role": "compliance_lead"},
    }
    os.environ["CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON"] = json.dumps(principals)
    try:
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "reviews.sqlite"
            app = create_app(review_db_path=db_p)
            client = TestClient(app)

            # Reads & /api/analyze MUST fail without valid token (403)
            assert client.get("/api/reviews").status_code == 403
            assert client.post("/api/analyze", json={"request_id": "demo_crop_and_infeasible_test"}).status_code == 403
            r_ana = client.post(
                "/api/analyze",
                headers={"X-Reviewer-Token": "tok_mgr"},
                json={"request_id": "demo_crop_and_infeasible_test"},
            ).json()
            dig = r_ana["certificate_digest"]
            assert client.get(f"/api/certificates/demo_crop_and_infeasible_test/{dig}").status_code == 403
            assert client.get(f"/api/certificates/demo_crop_and_infeasible_test/{dig}", headers={"X-Reviewer-Token": "tok_mgr"}).status_code == 200

            # Note: under strict NOT_DETECTED != CONFIRMED_ABSENT, demo_crop_and_infeasible_test has HUMAN_REVIEW_REQUIRED
            # Manager token CANNOT approve HUMAN_REVIEW_REQUIRED (403), even if body claims anything else
            r_mgr_app = client.post(
                "/api/review",
                headers={"X-Reviewer-Token": "tok_mgr"},
                json={"request_id": "demo_crop_and_infeasible_test", "certificate_digest": dig, "decision": "APPROVED"},
            )
            assert r_mgr_app.status_code == 403

            # Manager cannot issue compliance manual override (403)
            r_mgr_ov = client.post(
                "/api/override",
                headers={"X-Reviewer-Token": "tok_mgr"},
                json={"request_id": "demo_crop_and_infeasible_test", "ad_id": "ad_cn_1", "scope_id": "sc_d3_ny", "action": "WAIVE_EXCLUSION", "source_ids": ["ad_cn_1"], "rationale": "Manager try"},
            )
            assert r_mgr_ov.status_code == 403

            # Compliance lead issues authorized override -> invalidates active certificate `dig`!
            r_lead_ov = client.post(
                "/api/override",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "demo_crop_and_infeasible_test", "ad_id": "ad_cn_1", "scope_id": "sc_d3_ny", "action": "WAIVE_EXCLUSION", "source_ids": ["res_cn_addr"], "rationale": "Manual top-80% crop signoff by compliance lead."},
            )
            assert r_lead_ov.status_code == 200
            assert r_lead_ov.json()["override"]["principal"] == "carol_lead"

            # Old digest is now invalidated/superseded -> review attempt fails (409)
            r_old_rev = client.post(
                "/api/review",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "demo_crop_and_infeasible_test", "certificate_digest": dig, "decision": "APPROVED"},
            )
            assert r_old_rev.status_code == 409

            # Re-analyze cleanly reflects compliance override and new digest can be approved cleanly
            r_re = client.post(
                "/api/analyze",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "demo_crop_and_infeasible_test"},
            ).json()
            new_dig = r_re["certificate_digest"]
            r_ok = client.post(
                "/api/review",
                headers={"X-Reviewer-Token": "tok_lead"},
                json={"request_id": "demo_crop_and_infeasible_test", "certificate_digest": new_dig, "decision": "APPROVED"},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["entry"]["reviewer"] == "carol_lead"
            assert r_ok.json()["entry"]["reviewer_role"] == "compliance_lead"
    finally:
        os.environ.pop("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", None)


def test_concurrent_terminal_review_race_prevented():
    with tempfile.TemporaryDirectory() as td:
        app = create_app(review_db_path=Path(td) / "race.sqlite")
        client = TestClient(app)
        dig = client.post("/api/analyze", json={"request_id": "demo_authority_conflict"}).json()["certificate_digest"]

        def _hit(dec: str) -> int:
            return client.post(
                "/api/review",
                json={"request_id": "demo_authority_conflict", "certificate_digest": dig, "decision": dec},
            ).status_code

        with ThreadPoolExecutor(max_workers=4) as ex:
            codes = list(ex.map(_hit, ["APPROVED", "REJECTED", "APPROVED", "REJECTED"]))
        assert codes.count(200) == 1
        assert codes.count(409) == 3


def test_api_mocked_http_provider_execution_mode():
    called = {"count": 0}

    def _handler(_req: httpx.Request) -> httpx.Response:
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
        app = create_app(
            review_db_path=Path(td) / "rev.sqlite",
            model_adapter_factory=lambda mode: ModelAdapter(
                mode="live_gemini" if mode == "LIVE_GEMINI" else "deterministic",
                http_client_factory=lambda: httpx.Client(transport=transport),
            ),
        )
        res = TestClient(app).post("/api/analyze", json={"request_id": "demo_discrete_guardrail", "mode": "LIVE_GEMINI"})
        assert res.status_code == 200
        body = res.json()
        assert called["count"] == 1
        assert body["execution_mode"] == "MOCKED_PROVIDER"
        assert body["is_simulated"] is True
        assert body["execution_telemetry"]["total_tokens"] == 80
