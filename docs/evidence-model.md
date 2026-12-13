# Typed Evidence & Claim Entailment Model

Instead of verifying only that cited IDs exist inside a snapshot, CampaignGuard AI models every consequential conclusion as a typed `Claim` (`src/campaignguard/domain/evidence.py`) connected to `EvidenceRecord`s via executable `EvidenceEdge` predicates:

- `SUPPORTS`: Record matches target `ad_id`, `scope_id`/`market`, `request_id`, active non-superseded status, `<= as_of` cutoff, compatible units, and numeric tolerance.
- `CONTRADICTS`: Record establishes opposite numeric value (`> $0.05` mismatch), conflicting unit, or explicit compliance contradicting an exclusion.
- `INSUFFICIENT`: Underlying measurement is `pending` or observation completeness was false (e.g., unreadable creative image).
- `UNRELATED`: Real record that belongs to another request, another `ad_id`, another `scope_id`, is superseded (`superseded=True`), or relies on peer benchmark evidence for a client rollout claim.
- `UNAVAILABLE`: No qualifying outcome/secondary observation exists within cutoff.

## 10-Point Exclusion Audit (`ExclusionAuditor`)

Every candidate exclusion (`src/campaignguard/engines/exclusions.py`) is classified into explicit states:
`VERIFIED_EXCLUSION`, `VERIFIED_ELIGIBLE`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, or `REVIEW_REQUIRED`. Counterfactual solving quantifies whether flipping an uncertain exclusion alters the optimal allocation (`score_delta_if_included`), triggering escalation whenever uncertain exclusions change the budget plan.
