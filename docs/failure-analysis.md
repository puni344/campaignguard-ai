# Failure Analysis & Regression Families

All identified failure classes from baseline audits are encoded as generalized architectural mechanisms rather than case-ID special cases:

1. **Rationale Contradicts Bundle Allocation (`case_442` family):** Fixed by generating explanations from canonical `DecisionCertificate` (`engines/rationale.py`) and rejecting any free-text endorsement of non-selected dollar amounts or excluded ads (`test_phase3_4_certificate_and_regressions.py`).
2. **Infeasible Experiment Slot Endorsed (`case_459` family):** Fixed via joint all-condition `assess_experiment_slot` (`engines/feasibility.py`) checking cost, enrollment capacity, daily delivery duration, review window, and readout deadline simultaneously; unknown inputs remain `None`.
3. **Judge Verdict-vs-Prose Contradiction (`case_477` family):** Fixed via `audit_judge_payload` (`evaluation/judge_contract.py`), routing contradictory judge outputs to `REVIEW_REQUIRED`.
4. **Crop-Sensitive & Unreadable Vision Absence (`case_638`/`639` family):** Fixed via explicit `ObservationState` enum (`UNREADABLE` / `NOT_DETECTED` / `CONFLICTING` never equal `CONFIRMED_ABSENT`) + Pillow contrast diagnostics + exact crop extraction (`multimodal/verifier.py`).
5. **Overlapping Shared Cap Greedy Failure & Discrete `N > 18` Crash:** Fixed via SciPy HiGHS LP (`solve_continuous_lp`) and scalable MILP + Dinkelbach fractional optimizer (`solve_discrete_milp`).
6. **Authority Before Recency & Pending Reports (`case_164` & `case_189` families):** Fixed via `AuthorityTier` ranking prior to `reported_on` timestamp sorting (`storage/report_authority.py`).
