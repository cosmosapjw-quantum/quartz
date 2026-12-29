# R03 — Root Simple Regret, Realized Excess Risk & Discrete Concave-Hull Stopping

## 1. Realized Decision Loss Decomposition
Let $\theta_a \in [-1,1]$ be latent expected utility under a fixed opponent and continuation policy, $\mu_{ta} = E[\theta_a \mid \mathcal{F}_t]$, Bayes optimal risk $R_t^* = E[\max_a \theta_a \mid \mathcal{F}_t] - \max_a \mu_{ta}$, and realized action excess risk $\delta_t = \max_a \mu_{ta} - \mu_{t,b_t} \ge 0$.
Then the realized expected loss reduction from operator $c$ is:

$$\Delta L_t(c) = g_t(c) + \delta_t - E[\delta_{t+c} \mid \mathcal{F}_t, c].$$

- **Kernel-Proved Convexity**: MathHarness Lean 4 theorem `C7a9430a31a` (`mh_7a9430a31a5ffb02`, `PROVED_FORMAL_KERNEL`) certifies $g_t(c) \ge 0$ for consistent Bayesian updates with invariant $\theta$.
- **Negative Realized Gain Counterexample**: On XOR, $g_t(a,b) = 1/2$, $\delta_t = 0$, choosing the wrong final arm gives $\delta_{t+c} = 1$, so $\Delta L_t = -1/2 < 0$.
- **Validity Assumptions Exposed**: TT DAG sharing correlates node evaluations across branches; opponent strength shifts $\theta_a$ under non-stationary self-play; both invalidate exact finite-tree independence proofs unless verified empirically (`M03`/`G03`).

## 2. Exact XOR Complementarity (`fractions.Fraction`)
- $R^*(\emptyset) = 1/2$, $R^*(a) = 1/2$, $R^*(b) = 1/2$, $R^*(a,b) = 0$, $R_{\text{wrong}}(a,b) = 1$.

## 3. New Proposition (`H-R03-CONCAVE-HULL`)
**Theorem (Discrete Concave-Envelope Optimality Criterion)**: For a finite horizon of $H=2$ unit-cost blocks with cumulative expected risk reduction $g(0)=0, g(1), g(2)$ and shadow price $\lambda > 0$:
1. Myopic 1-step stopping ($g(1)/c_1 \le \lambda \Rightarrow$ stop) is optimal iff $g$ is discrete-concave ($g(1)/c_1 \ge g(2)/(c_1+c_2)$).
2. Whenever information is locally convex/complementary ($g(1)/c_1 < g(2)/(c_1+c_2)$), the exact optimal stopping criterion compares the **concave upper-hull slope** $\bar{s}_2 = \max(g(1)/c_1, g(2)/(c_1+c_2))$ against $\lambda$.
3. **Exact Numerical Witness**: At $\lambda = 1/5$, XOR has $g(1)/c_1 = 0 \le \lambda < 1/4 = \bar{s}_2$, so myopic stops at net gain `0` while concave-hull continues and earns net gain `1/10`. Conversely, on concave $g(1)=2/5, g(2)=1/2$, $2/5 \ge 1/4$ so myopic equals hull.

## 4. Consumer Mapping
Implemented as a deadline-gated analytical comparator (`0` vs `1` vs `2` coupled blocks) in `tools/v13/m03_controller.py` (`M03`) and evaluated on cloned root snapshots without oracle features.
