"""Phase 3 Hardened FastAPI service: auth-gated mutations, TOCTOU watermark locking & contract enforcement."""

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
    resolve_server_principal,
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
    selected_option_ids: list[str] | None = None
    selected_slot_names: list[str] | None = None
    discrete_options: list[dict[str, Any]] | None = None
    experiment_slot_specs: list[dict[str, Any]] | None = None
    exclusion_overrides: dict[str, dict[str, Any]] | None = None


class ReviewDecisionBody(BaseModel):
    request_id: str = Field(..., min_length=1)
    certificate_digest: str = Field(..., min_length=16)
    decision: str = Field(..., pattern="^(APPROVED|REJECTED|NEEDS_INFO)$")
    notes: str = ""


class ManualOverrideBody(BaseModel):
    request_id: str = Field(..., min_length=1)
    ad_id: str = Field(..., min_length=1)
    scope_id: str = Field(..., min_length=1)
    action: str = Field(..., pattern="^(EXCLUDE|WAIVE_EXCLUSION)$")
    source_ids: list[str] = Field(..., min_length=1)
    rationale: str = Field(..., min_length=3)


def create_app(
    data_dir: Path | None = None,
    review_db_path: Path | None = None,
    model_adapter_factory: Callable[[str], ModelAdapter | None] | None = None,
) -> FastAPI:
    repo_root = Path(__file__).resolve().parents[3]
    resolved_data = Path(data_dir) if data_dir else (repo_root / "examples" / "demo_campaign")
    resolved_review_db = Path(review_db_path) if review_db_path else (repo_root / "runtime" / "reviews.sqlite")
    review_store = PersistentReviewStore(resolved_review_db)

    app = FastAPI(title="CampaignGuard AI", version="3.0.0")
    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/health")
    def health() -> dict[str, Any]:
        has_auth = bool(
            os.environ.get("CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON", "").strip()
            or os.environ.get("CAMPAIGNGUARD_REVIEW_TOKEN", "").strip()
        )
        return {
            "status": "ok",
            "service": "campaignguard-ai",
            "data_dir": resolved_data.name,
            "live_api_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "review_auth_enforced": has_auth,
            "local_demo_only": not has_auth,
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
            "mode": "LOCAL_DEMO_SYNTHETIC_DATA",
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
    def analyze(
        body: AnalyzeRequestBody,
        x_reviewer_token: str | None = Header(default=None),
    ) -> JSONResponse:
        try:
            _auth_enforced, _principal = resolve_server_principal(x_reviewer_token)
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        if body.exclusion_overrides is not None:
            raise HTTPException(
                status_code=422,
                detail="Untrusted caller exclusion_overrides are prohibited; use authenticated POST /api/override.",
            )
        if body.prefer_signed is not True:
            raise HTTPException(
                status_code=422,
                detail="Caller cannot disable mandatory signed-reconciliation authority hierarchy (prefer_signed=False prohibited).",
            )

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
        auth_overrides, ov_watermark = review_store.get_active_overrides_with_watermark(req.request_id)

        try:
            cert, rationale = orch.analyze_request(
                req,
                prefer_signed=body.prefer_signed,
                discrete_options=body.discrete_options,
                experiment_slot_specs=body.experiment_slot_specs,
                selected_option_ids=body.selected_option_ids,
                selected_slot_names=body.selected_slot_names,
                authorized_overrides=auth_overrides,
                model_adapter=adapter,
                requested_mode=body.mode,
                allow_caller_contract_overrides=False,
            )
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=f"Model provider failed: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Authoritative contract violation: {exc}") from exc

        actual_mode = str(cert.execution_telemetry.get("actual_execution_mode") or "SIMULATED_OFFLINE")
        cert_digest = cert.digest_sha256
        cert_safe = _json_safe(cert)
        cert_ver = review_store.register_certificate(
            request_id=req.request_id,
            certificate_digest=cert_digest,
            disposition=cert.disposition.value,
            execution_mode=actual_mode,
            certificate_snapshot=cert_safe,
            expected_override_watermark=ov_watermark,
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
            "certificate": cert_safe,
            "rationale": export_rationale,
        })

    @app.post("/api/review")
    def submit_review(
        body: ReviewDecisionBody,
        x_reviewer_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        try:
            _auth_enforced, principal = resolve_server_principal(x_reviewer_token)
            entry = review_store.submit_review(
                request_id=body.request_id,
                certificate_digest=body.certificate_digest,
                principal=principal["principal"],
                principal_role=principal["role"],
                auth_mode=principal["auth_mode"],
                decision=body.decision,
                notes=body.notes,
            )
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ReviewConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        all_revs = review_store.list_reviews()
        return {"recorded": True, "total_reviews": len(all_revs), "entry": entry}

    @app.post("/api/override")
    def submit_manual_override(
        body: ManualOverrideBody,
        x_reviewer_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        try:
            _auth_enforced, principal = resolve_server_principal(x_reviewer_token)
            # Verify request, ad, scope, and source_ids exist in authoritative DB before accepting override
            repo = ReadOnlySQLiteRepo(resolved_data)
            reqs = {r.request_id: r for r in repo.load_requests("requests.csv")}
            if body.request_id not in reqs:
                raise HTTPException(status_code=404, detail=f"Unknown request_id: {body.request_id}")
            req = reqs[body.request_id]
            scopes = {s["scope_id"] for s in repo.get_scopes(req.request_id)}
            delivs = repo.get_deliveries(req.request_id, req.as_of)
            ads = repo.get_ads(req.request_id, req.campaign_id, req.as_of, deliveries=delivs)
            ad_lims = repo.get_ad_limits(req.request_id, req.campaign_id, req.as_of)
            auth_pkgs = repo.get_authoritative_discrete_packages(req.request_id)
            valid_pairs = (
                {(str(d["ad_id"]), str(d["scope_id"])) for d in delivs}
                | {(str(l["ad_id"]), str(l["scope_id"])) for l in ad_lims if l.get("ad_id") and l.get("scope_id")}
                | {(lg.ad_id, lg.scope_id) for pkg in auth_pkgs for lg in pkg.legs}
            )
            if (body.ad_id, body.scope_id) not in valid_pairs or body.ad_id not in ads or body.scope_id not in scopes:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid ad-to-scope membership ({body.ad_id}, {body.scope_id}) for {body.request_id}.",
                )

            pair_dids = {str(d["delivery_id"]) for d in delivs if str(d["ad_id"]) == body.ad_id and str(d["scope_id"]) == body.scope_id}
            valid_sources = (
                {body.scope_id, body.ad_id}
                | {str(r["report_id"]) for r in repo.get_outcome_reports(req.request_id, req.as_of) if str(r.get("delivery_id")) in pair_dids}
                | {str(r["report_id"]) for r in repo.get_secondary_reports(req.request_id, req.as_of) if str(r.get("delivery_id")) in pair_dids}
                | {
                    str(r["limit_id"]) for r in ad_lims
                    if (not r.get("ad_id") or str(r.get("ad_id")) == body.ad_id)
                    and (not r.get("scope_id") or str(r.get("scope_id")) == body.scope_id)
                }
                | {
                    r.restriction_id for r in repo.get_creative_restrictions(req.request_id, req.as_of)
                    if r.ad_id == body.ad_id and (r.scope_id is None or r.scope_id == body.scope_id)
                }
            )
            missing_src = [s for s in body.source_ids if s not in valid_sources]
            if missing_src:
                raise HTTPException(
                    status_code=422,
                    detail=f"Manual override cites unknown or out-of-scope source_ids for ({body.ad_id}, {body.scope_id}): {missing_src}",
                )

            ov = review_store.submit_manual_override(
                request_id=body.request_id,
                ad_id=body.ad_id,
                scope_id=body.scope_id,
                action=body.action,
                source_ids=body.source_ids,
                rationale=body.rationale,
                principal=principal["principal"],
                principal_role=principal["role"],
                auth_mode=principal["auth_mode"],
            )
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ReviewConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"recorded": True, "override": ov}

    @app.get("/api/reviews")
    def get_reviews(
        request_id: str | None = None,
        x_reviewer_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        try:
            auth_enforced, principal = resolve_server_principal(x_reviewer_token)
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {
            "auth_enforced": auth_enforced,
            "auth_mode": principal["auth_mode"],
            "reviews": review_store.list_reviews(request_id=request_id),
        }

    @app.get("/api/certificates/{request_id}/{certificate_digest}")
    def get_certificate_snapshot(
        request_id: str,
        certificate_digest: str,
        x_reviewer_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        try:
            _auth_enforced, principal = resolve_server_principal(x_reviewer_token)
        except ReviewAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        snap = review_store.get_certificate_snapshot(request_id, certificate_digest)
        if snap is None:
            raise HTTPException(status_code=404, detail="Certificate snapshot not found.")
        return {"auth_mode": principal["auth_mode"], **snap}

    return app


app = create_app()
