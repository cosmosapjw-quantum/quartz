# R08 — Statistical Guarantees, Selection-Bias Control & Weighted Hoeffding Spending

## 1. Drift Watchdog
Checked against `15f3a1986a00d548d3da56dab8233b336e931aee` (`QUARTZ = Q-value Uncertainty-Adaptive Root-risk Tree search, Zero-tunable`); frozen 51-clause spec untouched (`88612c878d3d11f7...`).

## 2. Classification of the 51 Frozen Clauses (`G_PROD_01..08`)

- **Deterministic Engineering / Safety Invariants (41 clauses)**: Memory/PSD bounds (`G_PROD_01`), AVX2/FMA parity & observer non-override (`G_PROD_02`), clean-archive bit-identical rebuild & no `-C target-cpu=native` (`G_PROD_03`), codec/perspective/`key169`/CUDA parity & VRAM (`G_PROD_04`), server lifecycle/TT peak/rollback/legacy-V5_eb (`G_PROD_05`), same-evaluator SHA match & `I9=0` (`G_PROD_06`), external rules oracles & 8 engines (`G_PROD_07`), full Rust/Foundry/Pytest/222-replay (`G_PROD_08`).
- **Finite-Sample Statistical Estimators (10 clauses)**: Exact regret deltas (`G_PROD_02`), `HardBudget(8ms)` p95/`>12ms`/`block0` (`G_PROD_04`), macro scores, lower-95 bounds, per-lane floors, BT-MLE Elo & CI95, Rapfi freestyle/fair scores, Gen2 non-degradation (`G_PROD_06`).

## 3. Why Berger IUT (`alpha = 0.05`) Failed as a Standalone Guarantee (`[P1-03]`)

Berger's Intersection-Union Test theorem ($\sup_{\theta \in \bigcup_j \Theta_j} P_\theta(\text{reject all}) \le \max_j \alpha_j$) requires **every component test $j$ to be individually valid at level $\alpha_j$ under the true data-generating process**. Four concrete counterexamples broke this premise in Origin173:
1. **Censoring**: Mapping `C=392` unfinished games to `0.5` draws biases the sample mean whenever censored games are asymmetric (`go9_cn 224/224`, `chess 124/224`).
2. **Cluster dependence**: Pairing color-swapped legs on the same opening introduces correlation $\rho \neq 0$, invalidating i.i.d. binomial standard errors.
3. **Adaptive reuse**: Re-tuning `fpu_for_cardinality173` / `rapfi_guard_pad` after observing `suite5 = 0.4853` turned the reused suite into an adaptively selected statistic.
4. **Multiple candidates / finite audit cap**: Stopping at $\le 5$ audit iterations proves finite termination only, NOT $\text{P}(\text{defect exists}) = 0$.

## 4. Weighted Hoeffding Sequential Spending Contract (`METHODS.md` §3)

For confirmatory panel $k \in \{1, 2, \dots\}$ on an immutable frozen candidate with independent paired-opening clusters $i$ (each cluster score $X_i = L_i \in [0, 1]$ averaging both color-swapped legs conservatively using worst-case censoring imputation $L_i$):
$$w_i = \frac{1}{7 \cdot |\mathcal{L}_{f(i)}| \cdot M_{\ell(i)}}, \qquad \sum_i w_i = 1, \qquad N_{\text{eff}} = \frac{1}{\sum_i w_i^2},$$
$$\alpha_k = \frac{0.05}{k(k+1)}, \qquad \sum_{k=1}^{\infty} \alpha_k = 0.05 \quad (\text{verified telescoping sum } 0.04999500 < 0.05),$$
$$\text{lower}_k = \sum_i w_i X_i - \sqrt{\frac{\ln(1/\alpha_k)}{2} \sum_i w_i^2}.$$

### Numerical Power & Effective Sample Size Table ($k=1, \alpha_1 = 0.0250$)

| Design (`pairs/lane` across 9 lanes) | Total Paired Games | Independent Opening Clusters | Effective $N_{\text{eff}} = 1/\sum w_i^2$ | Hoeffding Half-Width $\varepsilon$ | Dominance Criterion |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Standard 576-game suite (`32` pairs/lane) | 576 | 288 | 261.33 | $\pm 0.0840$ | `lower_1 > 0.50` (detects macro score $\ge 0.5840$) |
| Doubled 1,152-game suite (`64` pairs/lane) | 1,152 | 576 | 522.67 | $\pm 0.0594$ | `lower_1 > 0.50` (detects macro score $\ge 0.5594$) |

- **Tri-State Decision**: `SUPERIORITY_ESTABLISHED` iff `lower_k > 0.50` on an untouched confirmatory panel; `INCONCLUSIVE` if `lower_k <= 0.50` (report point estimate, `[L, U]` bounds, and cluster bootstrap CI honestly without claiming statistical dominance); `INVALID` if evaluator digest mismatch, broken pair, or unrecorded peeking occurs.
- **Never reset $k$** on a new branch if the same hypothesis is re-tested after modification!
- **Salvaged Component**: Paired color-swapped opening design & 7-family equal weighting.
- **Novel Construction**: Family-weighted Hoeffding telescoping $\alpha$-spending coupled with worst-case censoring imputation $X_i = L_i$ (`C08`, `tools/quartz174/arena.py`).
