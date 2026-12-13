# Decision Contract & Uncertainty Dispositions

Every analyzed campaign request produces a canonical `DecisionCertificate` (`src/campaignguard/domain/certificate.py`) accompanied by a strict `DecisionDisposition`:

| Disposition | Meaning | Conditions Triggering Status |
| --- | --- | --- |
| `VERIFIED_RECOMMENDATION` | All selected allocations, exclusions, feasibility checks, and citations pass deterministic and entailment gates. | All active `ClaimVerificationResult.verified == True`, zero unresolved material conflicts, `budget_conserved == True`. |
| `RECOMMENDATION_WITH_LIMITATIONS` | Allocation is feasible and conserved, but partial uncertainty exists (e.g., unknown experiment capacity or ambiguous secondary clause). | Partial uncertainty present without invalidating selected rollout math. |
| `HUMAN_REVIEW_REQUIRED` | Hard safety escalation triggered. Should **not** be auto-executed without reviewer sign-off. | Rejected contradictory rationale, `CONFLICTING_EVIDENCE` exclusion, uncertain exclusion affecting optimum, guardrail failure, or judge prose-vs-boolean mismatch. |
| `INSUFFICIENT_EVIDENCE` | Evidence needed to allocate any spend responsibly is incomplete or unrelated. | Zero feasible allocations due to unresolved pending/unavailable metrics or missing entailment. |
| `NO_FEASIBLE_ALLOCATION` | Solver established mathematical infeasibility under active budget/cap/guardrail constraints. | `solver_status == "INFEASIBLE"`; full budget returned unallocated cleanly. |
| `PROCESSING_FAILED` | Infrastructure or input validation error halted execution cleanly without polluting healthy batch siblings. | Raised validation/provider/repository error caught in batch isolator. |
