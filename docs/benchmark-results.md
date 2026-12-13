# Measured Benchmark & Verification Results

Every metric below was executed locally under `$0.00` live inference spend (`SIMULATED_OFFLINE` mode) with exact methodology, sample size, and limitations disclosed. Unmeasured quantities are explicitly marked `NOT MEASURED`.

## 1. Before vs After Architectural Comparison

| Capability / Evaluation | Frozen Baseline (Hackathon) | CampaignGuard AI (Upgraded) |
| --- | --- | --- |
| **Test Suite** | `87 / 87` unittest (`34.765s`) | `27 / 27` pytest + Hypothesis (`3.91s`), Ruff `0` errors |
| **Rationale Contradiction (`case_442` family)** | **Escaped both verifier & oracle** (`PASS_COMPLIANT`) | **Blocked deterministically** (`DecisionCertificate` + `audit_rationale_against_certificate` + `IndependentReferenceOracle`) |
| **Joint Experiment Feasibility (`case_459` family)** | **Escaped both verifier & oracle** (`PASS_COMPLIANT`) | **Rejected cleanly** (all conditions evaluated jointly; scheduling separated from creative arms) |
| **Judge Contradiction (`case_477` family)** | Contradictory `FAIL_SEMANTIC` returned raw | Flagged automatically as `REVIEW_REQUIRED` (`judge_contract.py`) |
| **Continuous Overlapping Caps (`ad_2+ad_3=80` vs greedy `50`/`0`)** | Greedy failed (`0.0`/`50.0` vs `80.0`) | **HiGHS LP optimal** (`80.00` outcomes, `exact_decimal_verified=True`) |
| **Discrete Solver Beyond `N=18`** | Crashed with `ValueError` at `N=19` | Solved via HiGHS MILP + Dinkelbach at `N=25` cleanly (`< 2s`) |
| **Media Path Traversal (`../`)** | **Unblocked** arbitrary file read / SHA-256 leak | Blocked via `PermissionError` (`ensure_safe_subpath`) |
| **Spreadsheet Formula Injection (`=CMD`)** | Unescaped raw CSV export | Escaped via `escape_csv_formula_cell` without altering machine JSON |
| **Multimodal Low-Contrast Absence** | Conflated unread text with absent | Explicitly separated as `ObservationState.UNREADABLE` (never `CONFIRMED_ABSENT`) |
| **Live End-to-End 5,000-Case Provider Run** | **NOT MEASURED** (500 RPD cap) | **NOT MEASURED** (Gemini Free Tier capped at `500 RPD`) |
| **Real-World Marketer Pilot** | **NOT MEASURED** | **PENDING** (`docs/pilot-protocol.md` prepared) |

## 2. Empirical Verification Runs (`scripts/run_benchmarks.py`)

### A. 5,000-Request Offline End-to-End Load Test
- **Methodology:** `CampaignGuardOrchestrator.analyze_request` over SQLite read-only retrieval, Pillow creative check, SciPy HiGHS LP solver, `DecisionCertificate`, and rationale audit (`SIMULATED_OFFLINE_DETERMINISTIC`, `$0.00` spend).
- **Sample Size:** `5,000` sequential requests.
- **Measured Results:** `135.564s` total (`2,213.0 cases/minute`), `p50 = 24.831 ms`, `p95 = 40.397 ms`, `p99 = 56.850 ms`, `peak memory = 4.35 MB` (`tracemalloc`).
- **Limitation:** Measures local SQLite + LP/verification throughput; does not represent live external LLM provider latency under API rate limits.

### B. Optimizer Reference Check (`solve_discrete_milp` & Property-Based LP)
- **Randomized Exact Check:** `50 / 50` randomized constraint instances (`N = 6` indivisible options) matched brute-force `Decimal` enumeration (`optimality_gap = 0.0`).
- **Hypothesis Property Check:** `40 / 40` randomized overlapping shared-cap LP tests satisfied exact budget and shared-cap conservation (`Decimal` verified).

### C. Independent Evaluator Mutation Study (`IndependentReferenceOracle`)
- **Corrupted Decisions Detected (`TPR`):** **`10 / 10` (`100%`)** covering rationale-allocation mismatch, infeasible experiment recommendation, full-budget spend misstatement when unallocated > 0, missing/wrong citations, ineligible scopes, budget imbalance, and suboptimal discrete choice. *(Note: Mutation 10 initially escaped on `"We select $120 full spend"` until `bud_norm` exemptions were restricted strictly to explicit `"budget"`/`"available"` phrases.)*
- **Valid Alternative False Rejections (`FPR`):** **`0 / 3` (`0.0%`)**.

### D. Multimodal Synthetic Corpus Benchmark (`MultimodalVerifier`)
- **Sample Size:** `30` Pillow-generated synthetic images (`15` containing legible street address text, `9` high-contrast clean frames, `6` ultra-low-contrast frames).
- **Measured Results:** `TP = 15`, `FP = 0`, `TN = 9`, `FN = 0`, `Abstained (UNREADABLE) = 6` -> `Precision = 1.0`, `Recall = 1.0`, `FNR = 0.0`, `FPR = 0.0`, `Abstention Rate = 20.0%`.
- **Limitation:** Measured on synthetic clean/low-contrast images; real-world perspective photography and stylized brand fonts against a live VLM remain **NOT MEASURED** offline.

### E. Calibration (`compute_calibration_metrics`)
- **Small-Sample Guard:** `N = 3` explicitly refuses threshold validation (`"INSUFFICIENT_LABELED_DATA"`).
- **Labeled Synthetic Set (`N = 30`):** Computed `Brier score` and `ECE` deterministically (`test_phase10_uncertainty_and_calibration.py`). Real-world calibration on live human-adjudicated campaign outcomes remains **NOT MEASURED**.
