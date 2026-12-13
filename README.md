# CampaignGuard AI

**Evidence-grounded, multimodal AI decision-support system for advertising performance analysis, constrained LP/MILP budget optimization, typed claim entailment, experiment feasibility verification, and uncertainty-aware human escalation.**

> Transformed from a completed 24-hour hackathon agent into an independently defensible portfolio engineering system following an adversarial red-team baseline audit.

---

## Why CampaignGuard AI Exists

Naive LLM marketing agents fail in five predictable ways:
1. **Narrative Contradictions:** Even after computing an optimal budget split, LLMs hallucinate prose recommending rejected standalone options (`rationale` vs `allocations` drift).
2. **Incomplete Citation Checks:** Checking whether a cited ID exists in a database fails to check whether the evidence applies to that exact ad/scope, is active, or actually supports the claim.
3. **Silent Visual False Negatives:** Treating "no text extracted" from a blurry/low-contrast creative as "confirmed compliant" creates legal and operational liability.
4. **Infeasible Experiment Proposals:** Recommending an A/B test without jointly checking media cost, enrollment capacity, daily delivery cadence, review days, and readout deadlines.
5. **Suboptimal Greedy Allocation & Overfitted Regexes:** Greedy continuous ranking fails when shared caps overlap across ads/markets, while campaign-noun regexes break on unseen phrasing.

## Core Architecture

```mermaid
flowchart LR
    DB["Read-Only SQLite (?mode=ro) & Briefs"] --> AUTH["Authority-Before-Recency Resolver"]
    MEDIA["Creatives (Path-Contained)"] --> MM["MultimodalVerifier (Pillow/FFmpeg/OCR/VLM)"]
    REQ["Request + Constraints"] --> SPEC["Typed Clause Requirement Extractor"]
    AUTH --> EV["Typed Evidence & Claim Graph"]
    MM --> EV
    EV --> EXCL["10-Point ExclusionAuditor + Counterfactual Check"]
    EXCL --> OPT["SciPy HiGHS LP / MILP Solver + Exact Decimal Check"]
    OPT --> CERT["Immutable DecisionCertificate"]
    CERT --> ESC["Hard Escalation Triggers & Safe Rationale"]
    CERT --> UI["FastAPI REST API & Review Workbench"]
```

### Key Implemented Guarantees
- **Canonical `DecisionCertificate` (`src/campaignguard/domain/certificate.py`):** Allocations, multi-grain guardrails (`ad_scope`, `market`, `account`), joint experiment feasibility, verified exclusions, and human-readable rationales all derive from one immutable artifact.
- **Typed Evidence & 10-Point Exclusions (`domain/evidence.py`, `engines/exclusions.py`):** Every claim evaluates explicit `SUPPORTS` / `CONTRADICTS` / `INSUFFICIENT` / `UNRELATED` / `UNAVAILABLE` edges with counterfactual sensitivity analysis (`would_change_optimal_allocation`).
- **HiGHS LP / MILP Optimization (`engines/optimizer.py`):** Exact continuous LP under arbitrary overlapping shared caps plus scalable discrete MILP + Dinkelbach linear-fractional CPO solver beyond `N > 18` options, post-checked in exact `Decimal`.
- **Independent Reference Oracle (`evaluation/independent_oracle.py`):** Zero shared imports with `campaignguard.engines`, `report_authority`, or `requirements`; detects `10 / 10` corrupted output mutations with `0 / 3` false rejections.
- **Security Firewall (`security/guards.py`):** Canonical path containment (`is_relative_to`), parameterized `?mode=ro` SQLite queries, zero-width Unicode NFKC normalization, prompt-injection detection, secret redaction, and spreadsheet formula escaping.
- **Interactive Product UI (`src/campaignguard/api/`):** FastAPI service and web workbench clearly separating **Simulated Offline Demo Mode** from optional **Live Gemini Mode**, including human review logging and zero autonomous ad spend.

---

## Quick Start (Fresh Clone)

```bash
git clone https://github.com/puni344/campaignguard-ai.git
cd campaignguard-ai
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# Build the synthetic legal demo database & media assets
python scripts/build_synthetic_demo.py

# Run full pytest + Hypothesis suite and Ruff linter
pytest -v
ruff check src tests scripts

# Run empirical benchmarks (5,000-case load test, MILP check, multimodal corpus, mutation study)
python scripts/run_benchmarks.py

# Launch FastAPI UI & Decision Review Workbench (http://127.0.0.1:8000)
uvicorn campaignguard.api.app:app --reload
```

*(Note: Live Gemini mode requires copying `.env.example` to `.env` and supplying `GEMINI_API_KEY`; all tests, demos, CI, and benchmarks run completely offline at `$0.00`.)*

---

## Measured Summary

- **Automated Tests:** `27 / 27` pytest + Hypothesis property/mutation/security/metamorphic/API tests passed (`3.91s`), Ruff `0` errors.
- **5,000-Request Offline Load Benchmark (`SIMULATED_OFFLINE`):** `135.564s` total (`2,213.0 cases/min`), `p50 = 24.831 ms`, `p95 = 40.397 ms`, `p99 = 56.850 ms`, `peak memory = 4.35 MB`.
- **MILP vs Exact Enumeration:** `50 / 50` exact matches (`optimality_gap = 0.0`).
- **Independent Evaluator Mutation Study:** `10 / 10` corrupted outputs detected (`100%`), `0 / 3` valid paraphrases falsely rejected.
- **Synthetic Multimodal Benchmark (`N=30`):** `Precision = 1.0`, `Recall = 1.0`, `FNR = 0.0`, `Abstention = 20.0%` on unreadable low-contrast inputs *(live VLM camera-photo recall NOT MEASURED offline)*.

---

## Documentation Index

- [`docs/phase0-baseline-audit.md`](docs/phase0-baseline-audit.md) — Baseline freeze & adversarial findings (`AUD-01`..`AUD-09`)
- [`docs/architecture.md`](docs/architecture.md) — System design, dataflows, and rejected alternatives
- [`docs/decision-contract.md`](docs/decision-contract.md) — Dispositions & canonical `DecisionCertificate`
- [`docs/evidence-model.md`](docs/evidence-model.md) — Typed claim-evidence relations & 10-point exclusion checks
- [`docs/optimization.md`](docs/optimization.md) — LP/MILP formulations & `Decimal` post-verification
- [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md) — Independent evaluator & calibration rules
- [`docs/threat-model.md`](docs/threat-model.md) — Security threat matrix & verified controls
- [`docs/benchmark-results.md`](docs/benchmark-results.md) — Complete reproducible measurements & scope notes
- [`docs/failure-analysis.md`](docs/failure-analysis.md) — Regression families & architectural fixes
- [`docs/pilot-protocol.md`](docs/pilot-protocol.md) — Real-world marketer validation plan (`PENDING`)
- [`docs/limitations.md`](docs/limitations.md) — Honest engineering boundaries
- [`OWNERSHIP_GUIDE.md`](OWNERSHIP_GUIDE.md) — Deep architectural guide, Q&A, pitch, and verified resume bullets
