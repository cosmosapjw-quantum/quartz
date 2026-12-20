# R05 — Cognitive Control & Order-Dependent Observer Hypotheses

## 1. Functional Separation (Shenhav et al. 2013 EVC — No Neural Identity Claim)
- **Controller (`ControllerState166`)**: Explicit mathematical decision law choosing `{Stop, CpuFastBlock, FocusTop2Block, GpuEval}` solely from statistical predictions, remaining deadline $D_{\text{call}}$, and cost estimates.
- **Observer (`ObserverModel166`)**: Read-only CPU estimator (`Stat`, `LSTM`, `PlasticCTM`, `CMM-Koopman`) mapping 16-dim prefix telemetry to 10 statistical predictions (`mean_rel_gap_delta`, `std`, `cov`, `q10/q50/q90`, `p_flip`, `pred_gain`, `pred_log_cost_us`, `sync_regime_score`). Never emits actions, stop bits, or budgets.

## 2. Static Uncertainty vs Sequential Evidence Accumulation
We test whether dynamic temporal state adds genuine predictive signal beyond instantaneous root snapshots:
- **H-R05-STATIC**: Instantaneous `(gap_12, top1_std, top12_share, hit_rate)` captures all predictable delta-gap variance (`Stat` ties `LSTM`/`PlasticCTM`/`CMM-Koopman`).
- **H-R05-ORDER**: Temporal trajectory order (oscillation of top-1/top-2 lead, variance shrinkage slope, flip rate history) improves out-of-sample `q10/q50/q90` pinball loss and flip Brier score on held-out families (`LOFGO`).

## 3. Distinguishing Perturbations (Implemented in `L02` & `M03`)
1. **Equal-Variance / Unequal-Sensitivity Pairs**: Two prefixes with identical instantaneous `gap_12` and `top1_std` where one exhibits monotonic convergence and the other exhibits alternating top-2 flips.
2. **History-Permutation Test**: Permute intermediate block order `[b_1..b_{t-1}]` while preserving `b_0` and `b_t`; static estimators are invariant, order-sensitive observers shift prediction.
3. **Observer-Blockade / Zero-Input / Non-Finite Test**: Force zero/NaN observer output and verify deterministic fallback to `Stat` with zero crashes, zero illegal moves, and bounded batch-1 latency ($\le 25\,\mu\text{s}$ p99).
4. **Confounding Check**: Observer wall-time cost is always subtracted from `rem_ns`; if dynamic observer overhead exceeds its predictive regret gain, `Stat` wins by Pareto dominance.
