# CampaignGuard AI — Technical Ownership Guide, Interview Prep & Resume Deliverables

## 1. Ownership & Development Attribution

- **User Direction & Product Constraints:** Defined project scope, adversarial review criteria, zero-cost budget rule (`$0.00`), competition data exclusion requirements, safety/escalation priorities, and release gates.
- **Engineering Architecture & AI-Assisted Implementation:** Co-designed and implemented inside a clean standalone repository (`campaignguard-ai`) building on verified mathematical/authority lessons from the completed December competition baseline while redesigning weak components (`DecisionCertificate`, typed `EvidenceEdge` graph, HiGHS LP/MILP optimizer, uncertainty-aware `MultimodalVerifier`, independent evaluator, FastAPI workbench). Every claim, security control, and benchmark was verified by executable tests and mutation runs in this workspace.

---

## 2. Key Architectural Decisions & Rejected Alternatives

1. **Separating LLMs from Arithmetic & Optimization:**
   - *Decision:* Restrict model interpretation to semantic parameters and generate financial allocations, guardrails, feasibility checks, and consequential rationales deterministically via `DecisionCertificate`.
   - *Why rejected alternative failed:* Allowing an LLM to summarize decisions freely caused `case_442`-style contradictions (endorsing a `$60` standalone option while `allocations_json` booked a `$42+$58` bundle).
2. **HiGHS LP/MILP + `Decimal` Post-Verification vs Greedy + `<= 18` Brute Force:**
   - *Decision:* Use SciPy `linprog` (`method="highs"`) for continuous overlapping shared caps and `milp` + Dinkelbach iterative fractional MILP beyond `N=14`, followed by exact `Decimal` constraint checks.
   - *Why rejected alternative failed:* Greedy ranking scored `50.0` (or `0.0` under cap saturation) instead of `80.0` LP optimum when an ad exhausted overlapping caps; exhaustive subset enumeration crashed above `N=18`.
3. **Uncertainty-First Visual States vs Boolean Vision Prompts:**
   - *Decision:* Separate `CONFIRMED_ABSENT` from `NOT_DETECTED`, `UNREADABLE`, `OCCLUDED`, `CONFLICTING`, and `INSPECTION_FAILED` (`MultimodalVerifier`).
   - *Why rejected alternative failed:* Treating missing text in a low-contrast/blurry image as proof of absence creates silent compliance violations.
4. **Truly Decoupled Independent Evaluator:**
   - *Decision:* Enforce zero shared imports between `campaignguard.evaluation.independent_oracle` and `campaignguard.engines` / `report_authority` / `requirements`, testing both corrupted mutation `TPR` (`10/10`) and valid-paraphrase `FPR` (`0/3`). *(In fact, testing valid paraphrases and mutations exposed and fixed a real `$budget` regex blind spot during development!)*

---

## 3. Difficult Interview Questions & Accurate Answers

- **Q: How do you prove a rationale cannot contradict an allocation?**
  *A:* Rationales are deterministically synthesized from `DecisionCertificate` (`engines/rationale.py`), and any external/LLM narrative undergoes `audit_rationale_against_certificate` which checks endorsement verbs (`book`/`fund`/`select`) against selected ad/scope/spend sets, verifies infeasible experiment slots are never recommended, ensures projected values carry `"projected"`, and falls back to `HUMAN_REVIEW_REQUIRED` if any contradiction occurs.
- **Q: Why can cross-product guardrail linearization stay exact inside a floating-point MILP?**
  *A:* Because secondary numerator/denominator counts per booking leg are fixed constants, $\frac{\sum \text{num}_j x_j}{\sum \text{den}_j x_j} \le \frac{L}{100} \iff \sum_j x_j (100\cdot \text{num}_j - L\cdot \text{den}_j) \le 0$ is exact linear in binary $x_j$, and we re-verify the returned subset strictly with exact `Decimal` cross-products. For linear-fractional `cost_per_outcome`, Dinkelbach parametric MILP iterates until exact `Decimal` convergence.
- **Q: What happens when a live semantic judge contradicts its own prose?**
  *A:* `audit_judge_payload` inspects both boolean `semantic_pass` and textual polarity (`affirming` vs `rejecting` cues, score vs zero issues), resolving contradictory results to `REVIEW_REQUIRED` rather than hiding or overriding the verdict.
- **Q: What is NOT yet proven about CampaignGuard AI?**
  *A:* (1) Real Gemini API live inference, live semantic judging, and real-world VLM camera-photo recall remain `NOT MEASURED` offline under our strict `$0.00` rule (while our local `RapidOcrEngine` `N=28` benchmark measured `0.70` legible address recall, `0.50` overall unabstained positive recall, `1.0` unreadable abstention, and `0.8929` end-to-end safe decision handling rate); (2) real-world performance marketer usability validation (`docs/pilot-protocol.md`) is `PENDING`; (3) `6,203.8 cases/min` (`p95=45.97 ms`, `OS RSS 167.31 -> 205.77 MB`) over `5,000` concurrent requests is an offline deterministic/solver workload measurement, not live external API throughput; (4) API workbench defaults locally to `LOCAL_DEMO_UNAUTHENTICATED` when environment tokens are unset and has no enterprise OAuth/SSO directory.

---

## 4. Three Verified Resume Bullets

- Engineered **CampaignGuard AI**, an evidence-grounded Python/FastAPI marketing decision system uniting an immutable SHA-256 `DecisionCertificate` (with `rendered_rationale` and claim verification), authoritative SQLite contracts (`discrete_packages`, `experiment_contracts`, `creative_restrictions`), transactional human review workflows (`BEGIN IMMEDIATE` + TOCTOU watermarks), and `73/73` passing pytest + Hypothesis + independent blind tests (`0` Ruff errors).
- Replaced greedy/exponential allocation heuristics with SciPy HiGHS LP/MILP and Dinkelbach fractional optimization verified in exact `Decimal` (including exact no-good cuts for solver tolerance edge cases and sub-cent LP budget trimming), matching an independent Decimal reference `30/30` across 3 objectives and sustaining `6,203.8 cases/min` (`p95 = 45.97 ms`, `0.89 MB` Python `tracemalloc` peak, `205.77 MB` OS RSS peak) across `5,000` diverse concurrent offline requests.
- Built a zero-shared-import (`ast`-verified) independent SQL/reference evaluator and restriction-specific multimodal verifier (`RapidOcrEngine` ONNX `N=28`: `1.0` precision, `0.70` legible recall, `1.0` unreadable abstention, `0.8929` safe decision handling rate; `SPEECH_LIKELY` vs `NON_SPEECH_TONE` window checks), catching `25/25` cross-family mutations (`0/8` false rejections) without fabricating live LLM/VLM or user-study claims.

---

## 5. 60-Second Pitch & 5-Minute Live Demo Flow

- **60-Second Pitch:** *"Marketing teams don't fail on ad spend because of bad arithmetic—they fail when dashboards contradict signed audits, cropped images hide non-compliant store addresses, experiment slots miss deadlines, and LLM narratives contradict their own optimizer outputs. I built CampaignGuard AI to lock AI reasoning inside a verifiable DecisionCertificate: read-only SQLite + path-contained Pillow/FFmpeg multimodal checks feed a HiGHS LP/MILP solver, a 10-point exclusion auditor, and a strictly independent oracle, routing unresolved ambiguity or judge contradictions to human review in a FastAPI workbench."*
- **5-Minute Demo Walkthrough:**
  1. Start `uvicorn campaignguard.api.app:app --reload` -> open `http://127.0.0.1:8000`.
  2. Click `demo_authority_conflict` -> show signed `out_d1_signed` ($4.00 CPO) beating newer dashboard `out_d1_dash`.
  3. Click `demo_discrete_guardrail` -> show bundle `$42 + $58` (`$20` unallocated) enforced by market `12%` cap (`15%` standalone rejected).
  4. Click `demo_crop_and_infeasible_test` -> show top-80% crop compliance + both experiment slots explicitly marked `INFEASIBLE` with exact failure reasons.
  5. Submit a Human Review decision via `/api/review` and run `pytest -v` in terminal.
