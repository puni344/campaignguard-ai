# Measured Benchmark & Verification Results

Every metric below was executed locally on `fix/final-release-closure` (merged to `main`) at `$0.00` live LLM expenditure, with **live**, **mocked**, **simulated**, and **deterministic** evaluations reported separately, and OCR **detection accuracy**, **abstention**, **safe decision handling**, and **business correctness** kept strictly separate.

## 1. Final Release Scorecard

| Component / Evaluation | Mode / Scope | Measured Metric | Honest Limitation |
| --- | --- | --- | --- |
| **Test Suite (`pytest -v` + Ruff)** | Offline Automated (`$0.00`) | **`76 / 76` passed** (+3 final release-closure tests), Ruff **`0` errors** | FastAPI `TestClient` uses `MockTransport` for HTTP model calls |
| **Adversarial Regression Suite (Originally Blind-Authored)** | Isolated Subagent Author (`N = 34` tests, 10 categories) | Pre-fix on `0baa28b`: **`11 / 34`** (`23` defects caught); Post-fix: **`34 / 34` passed** | Now classified as **adversarial regression tests** after guiding fixes (not an unseen locked holdout) |
| **Business Correctness: MILP Solver (`force_milp=True`)** | Deterministic HiGHS MILP (`30` trials, `3` objectives) | **`30 / 30` exact matches** vs independent pure-Decimal enumerator (`optimality_gap = 0.0`, `scipy_highs_milp` `30/30`) | Linear/binary MILP on finite `N=8` trials; continuous LP assumes constant marginal efficiency |
| **Business Correctness: Internal Regression Suite** | Deterministic + `RapidOCR` (`N = 8` internal scenarios) | **`8 / 8` passed** (`semantic_accuracy = 1.0`), **`25 / 25` cross-family mutations caught**, **`0 / 8` false rejections**, `2` abstention escalations | 8 internally authored scenarios (does not establish unseen generalization or production calibration) |
| **OCR Detection Accuracy (Without Abstentions)** | `RapidOcrEngine` ONNX (`N = 10` legible pos + `10` clutter neg) | `Precision = 1.0`, **`Legible Recall = 0.70 (7 / 10)`**, `Legible FNR = 0.30 (3 / 10)`, `Clutter FP = 0 / 10` | Missed `3 / 10` (`pos_02.jpg`, `pos_03.jpg`, `pos_08.jpg`) under rotation/accents/low JPEG |
| **OCR Abstention Metrics** | `RapidOcrEngine` ONNX (`N = 28`: incl. `4` hard-pos + `4` hard-neg) | `Unreadable Pos Abstention = 1.0 (4 / 4)`, `Unreadable Neg Abstention = 1.0 (4 / 4)`, `Overall Pos Recall = 0.50 (7 / 14)`, `Non-Detected Pos = 0.2143 (3 / 14)` | Low contrast synthetic frames trigger pillow variance gate (`UNREADABLE`) |
| **Raw OCR Safe Decision Handling** | Deterministic Accounting (`N = 28`) | **`25 / 28 = 89.29%` (`0.8929`)**: `(7 TP + 4 unreadable-pos abstentions + 10 clutter-neg + 4 unreadable-neg) / 28` | `3 / 28` legible misses (`pos_02.jpg`, `pos_03.jpg`, `pos_08.jpg`); at orchestrator layer, single-pass `NOT_DETECTED` escalates under active address rules |
| **Observation-State Routing Harness** | **SIMULATED** (`N = 3` controlled callbacks) | `DETECTED`, `CONFLICTING`, `UNREADABLE` routed accurately | **NOT** an accuracy measurement of OCR or VLM vision |
| **Live External Provider / VLM / Calibration** | External Gemini / VLM / Live Traffic | **NOT MEASURED** (`$0.00` offline rule; `compute_calibration_metrics` requires `N >= 20` labeled live samples) | Zero live provider validation, zero production calibration, zero customer impact claimed |
| **5,000-Case Diverse Concurrent Load** | `SIMULATED_OFFLINE_CONCURRENT_DIVERSE` (`4` threads, `2%` injected faults, `7` constraint profiles + malformed isolation) | `4,900` healthy + `100` isolated failures (`0` unexpected errors), **`3,674.0 cases/min`**, `total=81.656s`, `p50=58.66ms`, `p95=113.76ms`, `p99=134.29ms`, RSS `167.05 -> 209.33 MB`, `tracemalloc peak=0.89 MB` | Offline orchestration & solver load; does not reflect live Gemini RPM/TPM network queuing |
| **Repeated Single-Request Microbenchmark** | `SIMULATED_OFFLINE` (`N = 1,000` single template) | `37.400s` (`1,604.3 cases/min`), `p50=34.99ms`, `p95=55.75ms` | Measures repeated single-case latency floor only (no diversity) |
| **Real-World Marketer Pilot** | Human field trial | **PENDING** (`docs/pilot-protocol.md`) | No live marketing team usability study or customer impact measurement |

## 2. Complete 28-Sample RapidOCR Accounting Table (`scripts/run_benchmarks.py`)

Explicit accounting of all 28 individual samples supporting **`25 / 28 = 89.29%`** safe decision handling:

| ID | Filename | Category | GT Address | Observed State | Classification | OCR Safe Handled |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `pos_00.jpg` | `legible_positive` | `True` | `DETECTED` (`120MarketStreet`) | `TP_LEGIBLE_DETECTED` | `True` (1/28) |
| 2 | `pos_01.jpg` | `legible_positive` | `True` | `DETECTED` (`1111 450BroadwayAve`) | `TP_LEGIBLE_DETECTED` | `True` (2/28) |
| 3 | `pos_02.jpg` | `legible_positive` | `True` | `NOT_DETECTED` | `FN_LEGIBLE_MISSED` | `False` (Miss 1) |
| 4 | `pos_03.jpg` | `legible_positive` | `True` | `NOT_DETECTED` | `FN_LEGIBLE_MISSED` | `False` (Miss 2) |
| 5 | `pos_04.jpg` | `legible_positive` | `True` | `DETECTED` (`1111 18RueLafayette`) | `TP_LEGIBLE_DETECTED` | `True` (3/28) |
| 6 | `pos_05.jpg` | `legible_positive` | `True` | `DETECTED` (`1111 910Cedar Road`) | `TP_LEGIBLE_DETECTED` | `True` (4/28) |
| 7 | `pos_06.jpg` | `legible_positive` | `True` | `DETECTED` (`1111 550 OakLane`) | `TP_LEGIBLE_DETECTED` | `True` (5/28) |
| 8 | `pos_07.jpg` | `legible_positive` | `True` | `DETECTED` (`11 815PineDrive`) | `TP_LEGIBLE_DETECTED` | `True` (6/28) |
| 9 | `pos_08.jpg` | `legible_positive` | `True` | `NOT_DETECTED` | `FN_LEGIBLE_MISSED` | `False` (Miss 3) |
| 10 | `pos_09.jpg` | `legible_positive` | `True` | `DETECTED` (`1111 670FirstAvenue`) | `TP_LEGIBLE_DETECTED` | `True` (7/28) |
| 11 | `hard_pos_00.jpg` | `hard_unreadable_positive` | `True` | `UNREADABLE` (`std=0.0`) | `ABSTAINED_HARD_POSITIVE` | `True` (8/28) |
| 12 | `hard_pos_01.jpg` | `hard_unreadable_positive` | `True` | `UNREADABLE` (`std=0.0`) | `ABSTAINED_HARD_POSITIVE` | `True` (9/28) |
| 13 | `hard_pos_02.jpg` | `hard_unreadable_positive` | `True` | `UNREADABLE` (`std=0.0`) | `ABSTAINED_HARD_POSITIVE` | `True` (10/28) |
| 14 | `hard_pos_03.jpg` | `hard_unreadable_positive` | `True` | `UNREADABLE` (`std=0.0`) | `ABSTAINED_HARD_POSITIVE` | `True` (11/28) |
| 15 | `neg_00.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (12/28) |
| 16 | `neg_01.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (13/28) |
| 17 | `neg_02.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (14/28) |
| 18 | `neg_03.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (15/28) |
| 19 | `neg_04.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (16/28) |
| 20 | `neg_05.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (17/28) |
| 21 | `neg_06.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (18/28) |
| 22 | `neg_07.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (19/28) |
| 23 | `neg_08.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (20/28) |
| 24 | `neg_09.jpg` | `clutter_negative` | `False` | `NOT_DETECTED` | `CLUTTER_NOT_DETECTED` | `True` (21/28) |
| 25 | `hard_neg_00.jpg` | `hard_unreadable_negative` | `False` | `UNREADABLE` (`std=0.19`) | `ABSTAINED_HARD_NEGATIVE` | `True` (22/28) |
| 26 | `hard_neg_01.jpg` | `hard_unreadable_negative` | `False` | `UNREADABLE` (`std=0.19`) | `ABSTAINED_HARD_NEGATIVE` | `True` (23/28) |
| 27 | `hard_neg_02.jpg` | `hard_unreadable_negative` | `False` | `UNREADABLE` (`std=0.19`) | `ABSTAINED_HARD_NEGATIVE` | `True` (24/28) |
| 28 | `hard_neg_03.jpg` | `hard_unreadable_negative` | `False` | `UNREADABLE` (`std=0.19`) | `ABSTAINED_HARD_NEGATIVE` | `True` (25/28) |

## 3. Empirical Verification Notes (`scripts/run_benchmarks.py`)
1. **Separating Detection Recall (`0.70`) from Abstention (`1.0`) and Safe Handling (`25 / 28 = 89.29%`):** Real `rapidocr_onnxruntime` detected `7/10` legible positives (`0/10` clutter FPs) and missed `3/10` (`pos_02.jpg`, `pos_03.jpg`, `pos_08.jpg`), yielding `0.50` overall positive detection recall across all 14 positive images (`7/14`) alongside `4/4` unreadable-positive abstentions and `4/4` unreadable-negative abstentions. Combining `7 + 4 + 10 + 4 = 25` safe outcomes over `28` samples gives exact `89.29%` raw-OCR safe handling (`25 / 28`).
2. **Authoritative Contract Reconstruction & API Policies:** `validate_discrete_contract_structure` and `validate_experiment_contract_specs` now validate `contribution_per_outcome_usd`, reject extra keys, altered `contract_version`, and fractional/boolean integer counts, and return canonical reconstructed records rather than caller dictionaries; `POST /api/analyze` rejects `prefer_signed=False` (`HTTP 422`), `POST /api/override` validates `(ad_id, scope_id)` membership and scoped evidence, and manual waivers emit `AUTHORIZED_MANUAL_WAIVER` (`RECOMMENDATION_WITH_LIMITATIONS`).
