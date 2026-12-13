"""Provider-agnostic LLM adapter with strict separation of live/mocked/simulated execution."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from ..storage.quota_ledger import PersistentQuotaLedger

INTERPRETATION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "require_pooled_account_guardrail": {"type": "BOOLEAN"},
        "require_per_market_guardrail": {"type": "BOOLEAN"},
        "require_proposed_followup": {"type": "BOOLEAN"},
        "require_creative_audit": {"type": "BOOLEAN"},
        "require_audio_check": {"type": "BOOLEAN"},
        "crop_top_pct": {"type": "NUMBER", "nullable": True},
        "risk_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "summary_note": {"type": "STRING"},
    },
    "required": [
        "require_pooled_account_guardrail",
        "require_per_market_guardrail",
        "require_proposed_followup",
        "require_creative_audit",
        "require_audio_check",
        "risk_flags",
        "summary_note",
    ],
}


class ProviderError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class ModelUsageRecord:
    mode: str  # "SIMULATED_OFFLINE" | "MOCKED_PROVIDER" | "LIVE_GEMINI"
    provider: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    latency_ms: float
    retries: int
    cache_hit: bool
    usage_metadata_present: bool


class ModelAdapter:
    """Bounded adapter supporting deterministic offline, mocked HTTP transport, and live Gemini inference."""

    def __init__(
        self,
        mode: str = "deterministic",
        model_name: str = "gemini-2.5-flash",
        api_key_env: str = "GEMINI_API_KEY",
        quota_ledger: PersistentQuotaLedger | None = None,
        mock_fn: Callable[[str], dict[str, Any]] | None = None,
        http_client_factory: Callable[[], httpx.Client] | None = None,
        max_retries: int = 2,
    ) -> None:
        self.mode = mode
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.quota_ledger = quota_ledger
        self.mock_fn = mock_fn
        self.http_client_factory = http_client_factory
        self.max_retries = max_retries

    def interpret(self, prompt: str, response_schema: dict[str, Any] | None = None) -> tuple[dict[str, Any], ModelUsageRecord]:
        t0 = time.perf_counter()
        if self.mode != "live_gemini":
            if self.mock_fn is not None:
                payload = self.mock_fn(prompt)
                return payload, ModelUsageRecord(
                    mode="MOCKED_PROVIDER",
                    provider="mock_callback",
                    model=f"mock:{self.model_name}",
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    retries=0,
                    cache_hit=False,
                    usage_metadata_present=False,
                )
            return {"mode": "deterministic_offline"}, ModelUsageRecord(
                mode="SIMULATED_OFFLINE",
                provider="local_deterministic",
                model="none",
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                retries=0,
                cache_hit=False,
                usage_metadata_present=False,
            )

        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key and self.http_client_factory is None:
            raise ProviderError(f"Live mode requested but {self.api_key_env} is unset.", retryable=False)

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        gen_cfg: dict[str, Any] = {"temperature": 0.0, "responseMimeType": "application/json"}
        if response_schema is not None:
            gen_cfg["responseSchema"] = response_schema

        retries = 0
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.quota_ledger:
                self.quota_ledger.reserve_call("generate")
            try:
                client_cm = self.http_client_factory() if self.http_client_factory else httpx.Client(timeout=30.0)
                with client_cm as client:
                    resp = client.post(
                        url,
                        params={"key": api_key or "injected_test_transport"},
                        json={
                            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                            "generationConfig": gen_cfg,
                        },
                    )
                if resp.status_code in (429, 503):
                    if self.quota_ledger:
                        self.quota_ledger.record_outcome(False)
                    retries += 1
                    last_err = ProviderError(f"HTTP {resp.status_code}", status_code=resp.status_code, retryable=True)
                    if attempt < self.max_retries:
                        time.sleep(min(2.0, 0.25 * (2**attempt)))
                        continue
                    raise last_err
                if resp.status_code >= 400:
                    if self.quota_ledger:
                        self.quota_ledger.record_outcome(False)
                    raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:200]}", status_code=resp.status_code, retryable=False)

                body = resp.json()
                if self.quota_ledger:
                    self.quota_ledger.record_outcome(True)
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ProviderError("Model JSON payload must be an object.", retryable=False)
                um = body.get("usageMetadata") or {}
                has_meta = bool(um and ("promptTokenCount" in um or "totalTokenCount" in um))
                return parsed, ModelUsageRecord(
                    mode="MOCKED_PROVIDER" if self.http_client_factory is not None else "LIVE_GEMINI",
                    provider="gemini_mock_transport" if self.http_client_factory is not None else "gemini",
                    model=self.model_name,
                    prompt_tokens=um.get("promptTokenCount") if has_meta else None,
                    completion_tokens=um.get("candidatesTokenCount") if has_meta else None,
                    total_tokens=um.get("totalTokenCount") if has_meta else None,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    retries=retries,
                    cache_hit=False,
                    usage_metadata_present=has_meta,
                )
            except ProviderError:
                raise
            except Exception as exc:
                if self.quota_ledger:
                    self.quota_ledger.record_outcome(False)
                last_err = ProviderError(str(exc), retryable=True)
                if attempt < self.max_retries:
                    retries += 1
                    continue
                raise last_err from exc
        raise last_err or ProviderError("Unknown provider failure")
