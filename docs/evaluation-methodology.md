# Independent Evaluation & Calibration Methodology

## 1. Strict Code Independence

`src/campaignguard/evaluation/independent_oracle.py` never imports:

- `campaignguard.engines.*`
- `campaignguard.storage.report_authority`
- `campaignguard.domain.requirements`

It queries SQLite databases independently (`?mode=ro`), reconstructs deliverables from raw SQL rows, enumerates small discrete benchmarks directly, and parses rationales independently for spend/slot/exclusion contradictions.

## 2. Judge Consistency Contract (`judge_contract.py`)

Audits LLM semantic judge outputs to prevent `case_477`-style verdict contradictions:
- `semantic_pass=False` paired with affirming prose (`"allocation is correct"`) or `score == 5` with `issues == []` triggers `REVIEW_REQUIRED`.
- `semantic_pass=True` paired with semantic defect findings likewise triggers `REVIEW_REQUIRED`.

## 3. Calibration & Honest Threshold Policy (`uncertainty.py`)

CampaignGuard AI computes `Brier score` and `Expected Calibration Error (ECE)` strictly when $N \ge 20$ independently labeled evaluation records exist. Hardcoded thresholds such as `0.90` are explicitly flagged as unvalidated when $N < 20$.
