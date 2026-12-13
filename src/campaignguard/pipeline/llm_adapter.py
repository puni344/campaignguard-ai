"""Provider-agnostic LLM adapter with strict separation of live calls vs simulated offline execution."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from ..storage.quota_ledger import PersistentQuotaLedger


class ProviderError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class ModelUsageRecord:
    mode: str  # "SIMULATED_OFFLINE" | "LIVE_GEMINI"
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
    """Bounded adapter supporting deterministic/mock offline tests and optional live Gemini inference."""

    def __init__(
        self,
        mode: str = "deterministic",
        model_name: str = "gemini-2.5-flash",
        api_key_env: str = "GEMINI_API_KEY",
        quota_ledger: PersistentQuotaLedger | None = None,
        mock_fn: Callable[[str], dict[str, Any]] | None = None,
        max_retries: int = 2,
    ) -> None:
        self.mode = mode
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.quota_ledger = quota_ledger
        self.mock_fn = mock_fn
        self.max_retries = max_retries

    def interpret(self, prompt: str) -> tuple[dict[str, Any], ModelUsageRecord]:
        t0 = time.perf_counter()
        if self.mode != "live_gemini":
            payload = self.mock_fn(prompt) if self.mock_fn else {"mode": "deterministic_offline"}
            return payload, ModelUsageRecord(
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
        if not api_key:
            raise ProviderError(f"Live mode requested but {self.api_key_env} is unset.", retryable=False)

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        retries = 0
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.quota_ledger:
                self.quota_ledger.reserve_call("generate")
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(
                        url,
                        params={"key": api_key},
                        json={
                            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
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
                um = body.get("usageMetadata") or {}
                has_meta = bool(um and ("promptTokenCount" in um or "totalTokenCount" in um))
                return json.loads(text), ModelUsageRecord(
                    mode="LIVE_GEMINI",
                    provider="gemini",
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
