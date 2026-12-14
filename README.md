# CampaignGuard AI

**Evidence-grounded, multimodal AI decision-support system for advertising performance analysis, constrained LP/MILP budget optimization, typed claim entailment, experiment feasibility verification, and uncertainty-aware human escalation.**

> Transformed from a 24-hour hackathon agent and hardened through three independent adversarial code, trust-boundary, and final release-closure audits (`fix/final-release-closure` -> `main`, `v1.0.0`).

---

## Why CampaignGuard AI Exists

Naive LLM marketing agents fail in five predictable ways:
1. **Narrative Contradictions:** Even after computing an optimal budget split, LLMs hallucinate prose recommending rejected standalone options (`rationale` vs `allocations` drift).
2. **Disconnected Creative Eligibility:** Vision/audio inspection findings sit in summary metadata while prohibited ads still win budget allocations unless manually overridden.
3. **Silent Visual False Negatives:** Treating "no text detected" from low-contrast/unreadable media as "confirmed compliant" creates legal and brand risk.
4. **Infeasible Experiment & Untrusted Input Acceptance:** Recommending A/B slots without joint deadline/enrollment checks, or letting callers inject unverified economics/overrides.
5. **Suboptimal Greedy Allocation & Correlated Evaluators:** Greedy solvers fail pooled account ratios and overlapping caps, while evaluators sharing helpers with production miss the same bugs.

## Core Architecture

```mermaid
flowchart LR
    DB["Read-Only SQLite (?mode=ro) & Briefs"] --> AUTH["Authority-Before-Recency & Untrusted Input Validator"]
    MEDIA["Creatives (Path-Contained)"] --> MM["MultimodalVerifier (RapidOCR / Pillow / FFmpeg Audio)"]
    REQ["Request + ModelAdapter"] --> SPEC["Typed Clause Requirement Extractor"]
    AUTH --> EV["Typed Evidence Graph & Auto-Creative Eligibility"]
    MM --> EV
    EV --> EXCL["10-Point ExclusionAuditor + Counterfactual Check"]
    EXCL --> OPT["HiGHS LP (Pooled Guardrails) / MILP (Dinkelbach) + Decimal Check"]
    OPT --> CERT["Immutable DecisionCertificate (SHA-256 Digest)"]
    CERT --> ESC["Hard Escalation Triggers & Safe Rationale"]
    CERT --> REV["FastAPI REST API & Persistent SQLite Review Store"]
```

### Verified Guarantees (Traced in [`docs/claim-audit-matrix.md`](docs/claim-audit-matrix.md))
- **Canonical `DecisionCertificate` (`domain/certificate.py`):** Allocations, multi-grain guardrails (`ad_scope`, `market`, `account`), joint experiment feasibility, creative exclusions, deterministic fallbacks, claim verifications, triggers, and `rendered_rationale` bind to one immutable `digest_sha256`.
- **Genuine `ModelAdapter` Telemetry (`pipeline/llm_adapter.py`, `orchestrator.py`):** Only live external API responses emit `LIVE_GEMINI`; injected `httpx.MockTransport` tests report `MOCKED_PROVIDER`, and deterministic execution reports `SIMULATED_OFFLINE`. Live external key inference, live calibration, and customer impact remain **`NOT MEASURED` / unverified** at `$0.00` spend.
- **Authoritative Reconstructed Contracts (`storage/contracts.py`, `sqlite_repo.py`):** Normalized `discrete_packages.sqlite`, `experiment_contracts.sqlite`, and `creative_restrictions.sqlite` govern package pricing (`spend_usd`, `outcomes`, `contribution_per_outcome_usd`), ad-to-scope membership, exact Decimal precision, `contract_version`, and experiment capacities/deadlines (`validate_discrete_contract_structure`, `validate_experiment_contract_specs` reconstruct canonical DB records directly and never pass caller dicts to the optimizer; duplicate/empty selections and caller `exclusion_overrides` or `prefer_signed=False` return `HTTP 422`). Subset-restricted searches explicitly disclose `CALLER_RESTRICTED_SUBSET` rather than global optimality.
- **Structured Per-Placement Creative Entailment (`orchestrator.py`, `multimodal/verifier.py`):** NFKD Unicode folding, USPS/European suffix normalization, house/street/unit component comparison, conflicting-rule detection, delivery-aligned `window_ms` audio checks (`SPEECH_LIKELY` vs `NON_SPEECH_TONE`), and mandatory missing-asset checks prevent house-number/prefix/truncated/silent-bypass leaks while escalating unresolved assets cleanly.
- **HiGHS LP / MILP Optimization (`engines/optimizer.py`):** Continuous LP enforces pooled ratio-of-sums `ACCOUNT` / `MARKET` constraints, trims sub-cent positive overspend cleanly, and respects overlapping shared caps; MILP + Dinkelbach fractional CPO solver applies exact-`Decimal` no-good cuts and matches an independent Decimal enumerator `30/30` (`force_milp=True`) across `max_confirmed_outcomes`, `cost_per_outcome`, and `net_value`.
- **Independent Reference Oracle (`evaluation/independent_oracle.py`):** Zero shared imports with `campaignguard.*` (`ast`-verified); independently inspects SQLite tables, continuous pooled ratios, unknown experiment capacities, rationale consistency, and creative finding placements, detecting `25 / 25` cross-family mutations (`0 / 8` false rejections) across `8 / 8` internal regression scenarios alongside our separate `34`-test adversarial regression suite.
- **Transactional Auth-Gated Workbench (`storage/review_store.py`, `api/app.py`):** SQLite `BEGIN IMMEDIATE` transactions persist complete certificate JSON snapshots, TOCTOU override watermarks, stale/superseded rejection (`409`), ad-to-scope + source-scoped `POST /api/override` checks (never presenting `AUTHORIZED_MANUAL_WAIVER` exceptions as verified clearances), and server-mapped principal auth (`SERVER_PRINCIPAL_TOKEN` via `CAMPAIGNGUARD_REVIEW_PRINCIPALS_JSON` or `SHARED_TOKEN_RESTRICTED_DEMO` via `CAMPAIGNGUARD_REVIEW_TOKEN`; explicitly `LOCAL_DEMO_UNAUTHENTICATED` / `local_demo_only=True` when unconfigured).

---

## Quick Start (Fresh Clone)

```bash
git clone https://github.com/puni344/campaignguard-ai.git
cd campaignguard-ai
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

python scripts/build_synthetic_demo.py
pytest -v
ruff check src tests scripts
python scripts/run_benchmarks.py
uvicorn campaignguard.api.app:app --reload
```

*(Note: All tests, CI, RapidOCR, holdout evaluation, and benchmarks run completely offline at `$0.00`.)*

---

## Measured Verification Summary (`$0.00` Live Spend)

- **Automated Tests:** `76 / 76` pytest + Hypothesis + RapidOCR + API/auth + adversarial regression tests passed, Ruff `0` errors.
- **Independently Authored Adversarial Regression Suite (`tests/test_phase3_independent_blind_suite.py`):** `34 / 34` adversarial tests (originally authored in an isolated context against `0baa28b` -> `11 passed, 23 failed`, then retained as adversarial regression tests after guiding fixes — **not** an unseen holdout).
- **Genuine ONNX OCR (`RapidOcrEngine`, `N = 28`, metrics kept strictly separate — per-sample table in [`docs/benchmark-results.md`](docs/benchmark-results.md)):**
  - *Detection Accuracy (without abstentions):* `Precision = 1.0`, `Legible Address Recall = 0.70` (`7 / 10` legible positives detected; `3 / 10` missed: `pos_02.jpg`, `pos_03.jpg`, `pos_08.jpg`; `0 / 10` clutter FPs).
  - *Abstention Metrics:* `Unreadable Positive Abstention = 1.0` (`4 / 4`), `Unreadable Negative Abstention = 1.0` (`4 / 4`), `Overall Positive Detection Recall (with abstentions) = 0.50` (`7 / 14`), `Non-Detected Positive Rate = 0.2143` (`3 / 14`).
  - *Raw OCR Safe Decision Handling:* **`25 / 28 = 89.29%`** (`7 TP + 4 unreadable-pos abstentions + 10 clutter-neg + 4 unreadable-neg`; `3` raw-OCR misses separately escalate to `REVIEW_REQUIRED` at orchestrator level when mandatory address rules apply). *(Live VLM: `NOT MEASURED`; callback routing harness: `N = 3` simulated.)*
- **Business Correctness (Separate Offline Evaluation):** Internal regression suite (`8 / 8` passed, `semantic_accuracy = 1.0`, `2` abstentions, `25 / 25` mutations detected, `0 / 8` false rejections) + Forced MILP vs independent pure-Decimal enumerator (`30 / 30` exact matches, `optimality_gap = 0.0`). *(Production calibration and customer impact remain unmeasured/`PENDING`.)*
- **Diverse 5,000-Request Concurrent Load (`4` threads, `2%` injected faults):** `4,900` healthy across 7 distinct constraint profiles + `100` isolated malformed failures (`0` unexpected errors), `3,674.0 cases/min`, `p95 = 113.76 ms`, `OS RSS 167.05 -> 209.33 MB` (`tracemalloc peak 0.89 MB`). *(Offline deterministic/LP load; does not reflect live Gemini network quotas.)*

---

## Documentation Index

- [`docs/claim-audit-matrix.md`](docs/claim-audit-matrix.md) — Public claim -> call path -> test -> measured scope audit
- [`docs/phase0-baseline-audit.md`](docs/phase0-baseline-audit.md) — Phase 0 baseline freeze & `AUD-01`..`AUD-09` findings
- [`docs/benchmark-results.md`](docs/benchmark-results.md) — Full Phase 2 empirical measurements & limitations
- [`docs/architecture.md`](docs/architecture.md), [`docs/decision-contract.md`](docs/decision-contract.md), [`docs/evidence-model.md`](docs/evidence-model.md)
- [`docs/optimization.md`](docs/optimization.md), [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md), [`docs/threat-model.md`](docs/threat-model.md)
- [`docs/failure-analysis.md`](docs/failure-analysis.md), [`docs/pilot-protocol.md`](docs/pilot-protocol.md) (`PENDING`), [`docs/limitations.md`](docs/limitations.md)
- [`OWNERSHIP_GUIDE.md`](OWNERSHIP_GUIDE.md) — Architectural decisions, interview Q&A, pitch & verified bullets
