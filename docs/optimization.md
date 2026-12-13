# Optimization Formulations & Mathematical Boundaries

## 1. Continuous Divisible Allocation (HiGHS LP)

Given eligible candidates $i \in E$ with verified constant efficiency $e_i > 0$ (outcomes per dollar or positive net value per dollar), scope caps $S_s$, ad-scope caps $A_i$, and overlapping shared cap groups $C_k$:

$$\max_{x \ge 0} \sum_{i \in E} e_i x_i$$

subject to $\sum_{i \in E} x_i \le B$, scope bounds, variable upper bounds $\min(B, S_{s(i)}, A_i)$, and overlapping shared cap sums $\sum_{i \in G_k} x_i \le M_k$. Solved cleanly via `scipy.optimize.linprog(..., method="highs")` (`src/campaignguard/engines/optimizer.py`), quantized to cents, and post-checked in exact `Decimal`.

## 2. Discrete Bookings & Multi-Grain Guardrails (Exact Enumeration + HiGHS MILP)

For indivisible packages/bundles ($x_j \in \{0, 1\}$):

- **Budget, scope, ad caps, and mutual exclusivity** ($x_a + x_b \le 1$ per conflict pair) are exact linear integer constraints.
- **Secondary guardrails (`account`, `market`, `ad_scope`):** Cross-product linearization avoids floating-point ratio nonlinearity cleanly:
  $$\sum_j x_j \left(100 \cdot \text{num}_j - L \cdot \text{den}_j\right) \le 0$$
  where $\text{num}_j, \text{den}_j$ are fixed integers per candidate booking leg and $L$ is the limit percentage.
- **Linear-fractional `cost_per_outcome` minimization** on large $N > 14$: Dinkelbach iterative parametric MILP solves $\min \sum_j (\text{spend}_j - \lambda \cdot \text{outcomes}_j) x_j$ until exact `Decimal` convergence, avoiding silent mis-linearization.
- Every solver result runs an independent `Decimal` feasibility post-verification and records `solver_name`, `solver_status`, `optimality_verified`, and `runtime_ms`.
