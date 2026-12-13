# Contributing to CampaignGuard AI

Thank you for your interest in contributing to CampaignGuard AI.

## Local Setup

```bash
git clone https://github.com/puni344/campaignguard-ai.git
cd campaignguard-ai
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/build_synthetic_demo.py
pytest -v
ruff check src tests scripts
```

## Engineering Standards

1. **No Weakened Checks:** Never relax a financial, temporal, exclusion, or security check to make a test pass.
2. **Independent Evaluation Integrity:** Never import `campaignguard.engines.*`, `campaignguard.storage.report_authority`, or `campaignguard.domain.requirements` inside `campaignguard.evaluation.independent_oracle`.
3. **Zero Restricted Assets or Secrets:** Never commit `.env` files, API credentials, proprietary datasets, or private transcripts. All fixtures must remain synthetic or permissively licensed.
4. **Tests Required:** Any bug fix or constraint extension must include deterministic positive, negative, boundary, or property-based tests.
