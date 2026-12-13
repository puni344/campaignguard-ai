# CampaignGuard AI

**Evidence-grounded, multimodal AI decision-support system for advertising performance analysis, constrained LP/MILP budget optimization, typed claim entailment, experiment feasibility verification, and uncertainty-aware human escalation.**

> Transformed from a 24-hour hackathon agent and hardened through two independent adversarial code & evaluation audits (`main` -> `fix/phase2-adversarial-corrections`).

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
- **Canonical `DecisionCertificate` (`domain/certificate.py`):** Allocations, multi-grain guardrails (`ad_scope`, `market`, `account`), joint experiment feasibility, creative exclusions, deterministic fallbacks, and rationales bind to one immutable `digest_sha256`.
- **Genuine `ModelAdapter` Telemetry (`pipeline/llm_adapter.py`, `orchestrator.py`):** Only live external API responses emit `LIVE_GEMINI`; injected `httpx.MockTransport` tests report `MOCKED_PROVIDER`, and deterministic execution reports `SIMULATED_OFFLINE`. Live external key inference remains `NOT MEASURED` at `$0.00` spend.
- **Creative Findings Enforce Eligibility Automatically (`orchestrator.py`, `multimodal/verifier.py`):** Street-address detection (`DETECTED`) and silent-audio violations auto-exclude offending creatives from both continuous LP and discrete MILP plans; unreadable impactful media escalates to `HUMAN_REVIEW_REQUIRED`.
- **HiGHS LP / MILP Optimization (`engines/optimizer.py`):** Continuous LP enforces pooled ratio-of-sums `ACCOUNT` / `MARKET` constraints and overlapping shared caps; MILP + Dinkelbach fractional CPO solver scales beyond `N=18` and matches an independent Decimal enumerator `30/30` (`force_milp=True`) across `max_confirmed_outcomes`, `cost_per_outcome`, and `net_value`.
- **Independent Reference Oracle (`evaluation/independent_oracle.py`):** Zero shared imports with `campaignguard.engines`, `report_authority`, or `requirements`; detects `25 / 25` cross-family mutations (`0 / 8` false rejections) across `8 / 8` blind locked holdout scenarios.
- **Persistent Digest-Bound Reviews & Security Firewall (`storage/review_store.py`, `security/guards.py`):** SQLite persists human reviews bound strictly to exact `certificate_digest` and state transitions (token-enforced when `CAMPAIGNGUARD_REVIEW_TOKEN` is set; explicitly `UNAUTHENTICATED_LOCAL_DEV` otherwise), backed by `?mode=ro` parameterized SQLite, `Path.is_relative_to`, prompt-injection flags, and CSV formula escaping.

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

- **Automated Tests:** `34 / 34` pytest + Hypothesis + RapidOCR + Holdout + API integration tests passed, Ruff `0` errors.
- **Genuine ONNX OCR (`RapidOcrEngine`, `N = 28`):** `Precision = 1.0`, `Legible Address Recall = 0.70` (`7/10` legible caught across rotated/accented/low-JPEG samples; `0/10` clutter FPs), `Hard-Positive Abstention = 1.0` (`4/4` `UNREADABLE`). *(Live external VLM recall: `NOT MEASURED`; callback harness: `N = 3` simulated state routing).*
- **Blind Locked Holdout (`N = 8` + `25` Cross-Family Mutations):** `8 / 8` passed (`semantic_accuracy = 1.0`), `25 / 25` mutations detected (`0` escaped), `0 / 8` false rejections.
- **Forced MILP vs Independent Pure-Decimal Enumerator (`30` trials, `3` objectives):** `30 / 30` exact matches (`optimality_gap = 0.0`).
- **Diverse 5,000-Request Concurrent Load (`4` threads, `2%` injected faults):** `4,900` healthy + `100` isolated failures (`0` unexpected errors), `4,416.1 cases/min`, `p95 = 115.05 ms`, `OS RSS 169.95 -> 207.82 MB`. *(Offline deterministic/LP load; does not reflect live Gemini network quotas.)*

---

## Documentation Index

- [`docs/claim-audit-matrix.md`](docs/claim-audit-matrix.md) — Public claim -> call path -> test -> measured scope audit
- [`docs/phase0-baseline-audit.md`](docs/phase0-baseline-audit.md) — Phase 0 baseline freeze & `AUD-01`..`AUD-09` findings
- [`docs/benchmark-results.md`](docs/benchmark-results.md) — Full Phase 2 empirical measurements & limitations
- [`docs/architecture.md`](docs/architecture.md), [`docs/decision-contract.md`](docs/decision-contract.md), [`docs/evidence-model.md`](docs/evidence-model.md)
- [`docs/optimization.md`](docs/optimization.md), [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md), [`docs/threat-model.md`](docs/threat-model.md)
- [`docs/failure-analysis.md`](docs/failure-analysis.md), [`docs/pilot-protocol.md`](docs/pilot-protocol.md) (`PENDING`), [`docs/limitations.md`](docs/limitations.md)
- [`OWNERSHIP_GUIDE.md`](OWNERSHIP_GUIDE.md) — Architectural decisions, interview Q&A, pitch & verified bullets
