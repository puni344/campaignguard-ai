# System Architecture

CampaignGuard AI decouples semantic interpretation from arithmetic, authority resolution, LP/MILP optimization, typed claim entailment, and human escalation.

```mermaid
flowchart TD
    REQ["AnalysisRequest + Budget + Secondary Rule"] --> FW["Security Firewall (NFKC + Injection Check)"]
    SQL["Read-Only SQLite (?mode=ro) + Briefs"] --> AUTH["Authority-Before-Recency Resolver"]
    MEDIA["Creatives (Path-Contained)"] --> MM["MultimodalVerifier (Pillow + FFmpeg + OCR/VLM)"]
    FW --> REQSPEC["Typed ExtractedRequirementSpec"]
    AUTH --> EVGRAPH["Typed EvidenceRecord Index"]
    MM --> EVGRAPH
    MM --> EXCL["10-Point ExclusionAuditor + Counterfactual Check"]
    EVGRAPH --> EXCL
    EXCL --> OPT["SciPy HiGHS LP / MILP Solver + Exact Decimal Verifier"]
    OPT --> FEAS["Joint Experiment Slot Feasibility"]
    FEAS --> CERT["Canonical DecisionCertificate"]
    EXCL --> CERT
    CERT --> ESC["Hard Escalation & Disposition Engine"]
    ESC --> RAT["Deterministic Certificate Rationale + Post-Validator"]
    CERT --> IND["IndependentReferenceOracle (Zero Shared Logic)"]
```

## Design Alternatives Considered & Trade-Offs

1. **Pure ReAct Agent vs Hybrid Deterministic Core:** Keeping LLMs away from arithmetic and ratio pooling eliminated summation/rounding bugs and reduced API cost, while typed post-verification catches malformed interpretations.
2. **Regex Rules vs Domain-Neutral Clause Schema:** Baseline regexes matched dataset-specific nouns (`matcha`, `cocoa`). Moving to structural syntax separation (`ExtractedRequirementSpec`) + counterfactual checks handles unseen paraphrases without benchmark overfitting.
3. **Greedy Continuous Solver vs SciPy HiGHS LP/MILP:** Greedy ranking violates optimality when shared caps overlap across multiple ads/scopes. Formulating exact linear inequalities + Dinkelbach discrete MILP restores global optimality within HiGHS tolerances, followed by exact `Decimal` verification.
4. **LLM Free-Text Rationale vs Canonical `DecisionCertificate`:** Baseline `case_442` and `case_459` failed because the LLM wrote a narrative contradicting the optimizer/feasibility outputs. Deriving explanations from one immutable `DecisionCertificate` prevents post-optimization drift.
