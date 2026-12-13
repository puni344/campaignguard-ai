# Measured Benchmark & Verification Results

Every metric below was executed locally on branch `fix/phase2-adversarial-corrections` at `$0.00` live LLM expenditure, with **live**, **mocked**, **simulated**, and **deterministic** evaluations reported separately.

## 1. Phase 2 Summary Scorecard

| Component / Evaluation | Mode / Scope | Measured Metric | Honest Limitation |
| --- | --- | --- | --- |
| **Test Suite (`pytest -v` + Ruff)** | Offline Automated (`$0.00`) | **`34 / 34` passed** (`51.27s`), Ruff **`0` errors** | FastAPI `TestClient` uses `MockTransport` for HTTP model calls |
| **MILP Solver (`force_milp=True`)** | Deterministic HiGHS MILP (`30` trials, `3` objectives) | **`30 / 30` exact matches** vs independent pure-Decimal enumerator (`optimality_gap = 0.0`, `scipy_highs_milp` `30/30`) | Linear/binary MILP on finite `N=8` trials; continuous LP assumes constant marginal efficiency |
| **Genuine Local OCR (`RapidOcrEngine`)** | Deterministic ONNX (`N = 28` diverse Pillow images) | `Address Precision = 1.0`, **`Legible Recall = 0.70 (7/10)`**, `Clutter FP = 0/10`, **`Hard-Pos Abstention = 1.0 (4/4)`** | Missed `3/10` rotated/accented/low-JPEG legible cases; shows real OCR degradation |
| **Observation-State Routing Harness** | **SIMULATED** (`N = 3` controlled callbacks) | `DETECTED`, `CONFLICTING`, `UNREADABLE` routed accurately | **NOT** an accuracy measurement of OCR or VLM vision |
| **Live Multimodal VLM** | External VLM API | **NOT MEASURED** | Strict `$0.00` live inference constraint offline |
| **Blind Locked Holdout + Mutations** | Deterministic + `RapidOCR` (`N = 8` blind scenarios) | **`8 / 8` passed** (`semantic_accuracy = 1.0`), **`25 / 25` cross-family mutations caught**, **`0 / 8` false rejections**, `1` escalation (`ha5_low`) | Synthetic blind scenarios authored for adversarial domain validation |
| **5,000-Case Diverse Concurrent Load** | `SIMULATED_OFFLINE_CONCURRENT_DIVERSE` (`4` threads, `2%` injected faults) | `4,900` healthy + `100` isolated failures (`0` unexpected errors), **`4,416.1 cases/min`**, `p50=32.82ms`, `p95=115.05ms`, `p99=133.92ms`, RSS `169.95 -> 207.82 MB`, `tracemalloc peak=0.84 MB` (`500`-req slice) | Offline orchestration & solver load; does not reflect live Gemini RPM/TPM network queuing |
| **Repeated Single-Request Microbenchmark** | `SIMULATED_OFFLINE` (`N = 1,000` single template) | `42.933s` (`1,397.5 cases/min`), `p50=41.05ms`, `p95=49.92ms` | Measures single-case latency floor only (no diversity) |
| **Real-World Marketer Pilot** | Human field trial | **PENDING** (`docs/pilot-protocol.md`) | No live marketing team usability study completed |

## 2. Empirical Verification Notes (`scripts/run_benchmarks.py`)
1. **Why Genuine OCR Achieved 70% Rather Than 100% Recall:** Replacing Phase 1's pixel-box check with real `rapidocr_onnxruntime` across arbitrary coordinates, rotations (`±10°`), German/French street names, noise, and low JPEG compression (`quality=12`–`20`) surfaced genuine spacing and character misses (`3/10` legible missed), zero false alarms on `10/10` receipt/promo clutter negatives, and `4/4` `UNREADABLE` abstentions on ultra-low-contrast positive creatives.
2. **Real Pooled Guardrail Fix:** On `hold_h2_pooled_account` / `test_defect6a`, blending an individually above-limit candidate (`12% > 10%`) with a `0%` candidate yields `35.00` outcomes at `10.00%` pooled account defect rate vs `10.00` outcomes if dropped naively.
3. **Trust Boundaries & Persistent Review:** `validate_untrusted_caller_specs` rejects unknown ads/scopes and >`5x` forged ROI efficiency (`HTTP 422`), while `PersistentReviewStore` binds every human decision to exact `certificate_digest` + SQLite transitions across process restarts.
