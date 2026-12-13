"""Phase 14 + Phase 2 Hardening: FastAPI service with real ModelAdapter wiring, persistent reviews & trust boundary checks."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..pipeline.llm_adapter import ModelAdapter, ProviderError
from ..pipeline.orchestrator import CampaignGuardOrchestrator
from ..security.guards import escape_csv_formula_cell
from ..storage.review_store import (
    PersistentReviewStore,
    ReviewAuthorizationError,
    ReviewConflictError,
)
from ..storage.sqlite_repo import ReadOnlySQLiteRepo


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    if hasattr(obj, "value"):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _json_safe(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


class AnalyzeRequestBody(BaseModel):
    request_id: str = Field(..., min_length=1)
    mode: str = Field(default="SIMULATED_OFFLINE", pattern="^(SIMULATED_OFFLINE|LIVE_GEMINI)$")
    prefer_signed: bool = True
    spreadsheet_safe_csv: bool = False
    discrete_options: list[dict[str, Any]] | None = None
    experiment_slot_specs: list[dict[str, Any]] | None = None
    exclusion_overrides: dict[str, dict[str, Any]] | None = None


class ReviewDecisionBody(BaseModel):
    request_id: str = Field(..., min_length=1)
    certificate_digest: str = Field(..., min_length=16)
    reviewer: str = Field(..., min_length=1)
    reviewer_role: str = Field(default="marketing_manager")
    decision: str = Field(..., pattern="^(APPROVED|REJECTED|NEEDS_INFO)$")
    notes: str = ""


def create_app(
    data_dir: Path | None = None,
    review_db_path: Path | None = None,
    model_adapter_factory: Callable[[str], ModelAdapter | None] | None = None,
) -> FastAPI:
    repo_root = Path(__file__).resolve().parents[3]
    resolved_data = Path(data_dir) if data_dir else (repo_root / "examples" / "demo_campaign")
    resolved_review_db = Path(review_db_path) if review_db_path else (repo_root / "runtime" / "reviews.sqlite")
    review_store = PersistentReviewStore(resolved_review_db)

    app = FastAPI(title="CampaignGuard AI", version="2.0.0")
    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "campaignguard-ai",
            "data_dir": resolved_data.name,
            "live_api_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "review_auth_enforced": bool(os.environ.get("CAMPAIGNGUARD_REVIEW_TOKEN", "").strip()),
        }

    @app.get("/")
    def index() -> FileResponse:
        idx = static_dir / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="UI bundle missing")
        return FileResponse(idx)

    @app.get("/api/demo/requests")
    def list_demo_requests() -> dict[str, Any]:
        repo = ReadOnlySQLiteRepo(resolved_data)
        reqs = repo.load_requests("requests.csv")
        return {
            "mode": "SIMULATED_OFFLINE_DEMO_DATA",
            "requests": [
                {
                    "request_id": r.request_id,
                    "campaign_id": r.campaign_id,
                    "objective": r.objective.value,
                    "budget_usd": float(r.budget_usd),
                    "as_of": r.as_of,
                    "decision_deadline": r.decision_deadline,
                    "secondary_rule": f"{r.secondary_metric} {r.secondary_operator} {r.secondary_limit_pct}%",
                    "question": r.question,
                }
                for r in reqs
            ],
        }

    @app.post("/api/analyze")
    def analyze(body: AnalyzeRequestBody) -> JSONResponse:
        adapter: ModelAdapter | None = None
        if model_adapter_factory is not None:
            adapter = model_adapter_factory(body.mode)
        elif body.mode == "LIVE_GEMINI":
            if not os.environ.get("GEMINI_API_KEY", "").strip():
                raise HTTPException(status_code=400, detail="LIVE_GEMINI selected but GEMINI_API_KEY is not set.")
            adapter = ModelAdapter(mode="live_gemini")

        repo = ReadOnlySQLiteRepo(resolved_data)
        reqs = {r.request_id: r for r in repo.load_requests("requests.csv")}
        if body.request_id not in reqs:
            raise HTTPException(status_code=404, detail=f"Unknown request_id: {body.request_id}")

        orch = CampaignGuardOrchestrator(resolved_data)
        req = reqs[body.request_id]
        disc = body.discrete_options
        slots = body.experiment_slot_specs
        if disc is None and body.request_id == "demo_discrete_guardrail":
            disc = [
                {"option_id": "seattle_standalone", "mutually_exclusive_with": ["bundle_sea_bos"], "legs": [{"ad_id": "ad_tv_1", "scope_id": "sc_d2_sea", "region": "Seattle", "spend_usd": 60, "outcomes": 12, "sec_num": 3, "sec_den": 20}]},
                {"option_id": "boston_standalone", "mutually_exclusive_with": ["bundle_sea_bos"], "legs": [{"ad_id": "ad_tv_2", "scope_id": "sc_d2_bos", "region": "Boston", "spend_usd": 60, "outcomes": 8, "sec_num": 1, "sec_den": 20}]},
                {"option_id": "bundle_sea_bos", "mutually_exclusive_with": ["seattle_standalone", "boston_standalone"], "legs": [
                    {"ad_id": "ad_tv_1", "scope_id": "sc_d2_sea", "region": "Seattle", "spend_usd": 42, "outcomes": 10, "sec_num": 1, "sec_den": 12},
                    {"ad_id": "ad_tv_2", "scope_id": "sc_d2_bos", "region": "Boston", "spend_usd": 58, "outcomes": 7, "sec_num": 1, "sec_den": 18},
                ]},
            ]
        if slots is None and body.request_id == "demo_crop_and_infeasible_test":
            slots = [
                {"slot_name": "Standard Slot", "arm_media_costs_usd": [14, 14], "one_time_setup_fee_usd": 0, "required_per_arm": 24, "available_per_arm": 30, "daily_capacity_per_arm": 12, "review_days": 2, "start_date_iso": "2026-02-22", "deadline_iso": "2026-02-25"},
                {"slot_name": "Accelerated Slot", "arm_media_costs_usd": [11, 11], "one_time_setup_fee_usd": 0, "required_per_arm": 16, "available_per_arm": 13, "daily_capacity_per_arm": 16, "review_days": 1, "start_date_iso": "2026-02-22", "deadline_iso": "2026-02-25"},
            ]

        ex_ov = None
        if body.exclusion_overrides:
            ex_ov = {tuple(k.split("|")): v for k, v in body.exclusion_overrides.items() if "|" in k}

        try:
            cert, rationale = orch.analyze_request(
                req,
                prefer_signed=body.prefer_signed,
                discrete_options=disc,
                experiment_slot_specs=slots,
                exclusion_overrides=ex_ov,
                model_adapter=adapter,
                requested_mode=body.mode,
                verify_untrusted_inputs=True,
            )
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=f"Model provider failed: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Untrusted input rejected: {exc}") from exc

        actual_mode = str(cert.execution_telemetry.get("actual_execution_mode") or "SIMULATED_OFFLINE")
        cert_digest = cert.digest_sha256
        cert_ver = review_store.register_certificate(
            request_id=req.request_id,
            certificate_digest=cert_digest,
            disposition=cert.disposition.value,
            execution_mode=actual_mode,
        )

        export_rationale = escape_csv_formula_cell(rationale) if body.spreadsheet_safe_csv else rationale
        return JSONResponse({
            "execution_mode": actual_mode,
            "requested_mode": body.mode,
            "is_simulated": actual_mode != "LIVE_GEMINI",
            "disposition": cert.disposition.value,
            "certificate_digest": cert_digest,
            "certificate_version": cert_ver,
            "execution_telemetry": cert.execution_telemetry,
            "certificate": _json_safe(cert),
            "rationale": export_rationale,
        })

    @app.post("/api/review")
    def submit_review(
        body: ReviewDecisionBody,
        x_reviewer_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        configured_tok = os.environ.get("CAMPAIGNGUARD_REVIEW_TOKEN", "").strip()
        auth_enforced = bool(configured_tok)
        tok_valid = bool(configured_tok and x_reviewer_token == configured_tok)
        try:
            entry = review_store.submit_review(
                request_id=body.request_id,
                certificate_digest=body.certificate_digest,
                reviewer=body.reviewer,
                reviewer_role=body.reviewer_role,
                decision=body.decision,
                notes=body.notes,
                auth_enforced=auth_enforced,
                token_valid=tok_valid,
            )
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ReviewConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        all_revs = review_store.list_reviews()
        return {"recorded": True, "total_reviews": len(all_revs), "entry": entry}

    @app.get("/api/reviews")
    def get_reviews(request_id: str | None = None) -> dict[str, Any]:
        return {"reviews": review_store.list_reviews(request_id=request_id)}

    return app


app = create_app()
