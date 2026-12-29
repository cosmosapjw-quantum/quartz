# R05 — Cognitive Control Separation & Koopman Spectral Contraction

## 1. Observer Role Constraint (Read-Only Feedback)
`ObserverModel166` (`stat`, `LSTM`, `PlasticCTM`, `CMM-Koopman`) maps 16-dim prefix telemetry (`gap_12`, entropy, flip indicators, variance, hit rate) to 10 statistical forecasts. It **cannot** emit actions, stop flags, or budgets; `ControllerState166` remains an explicit mathematical rule. Zero future rewards or hidden opponent states are allowed. `O1–O6` are never used for tuning.

## 2. Perturbations
1. **Input-Swap / History-Permutation**: shuffle intermediate blocks `[b_1..b_{t-1}]` fixing `b_0, b_t`.
2. **Zero / NaN / Unresponsive Observer**: force all-zero or non-finite output -> deterministic fallback to `Stat` with zero crash.
3. **Equal-Variance / Unequal-Order**: monotone decay vs alternating top-2 flips.

## 3. New Proposition (`H-R05-KOOPMAN-CONTRAST`)
**Spectral-Radius Contraction Bound for CMM-Koopman Observer**:
For a discrete linear-observable rollout $z_{t+1} = K z_t + B u_t$, enforcing spectral radius $\rho(K) \le 1$ guarantees bounded forecast drift on flat search plateaus ($0.92^{16} = 0.2634 < 1$), whereas unconstrained $\rho(K) = 1.08$ amplifies flat-plateau error by $1.08^{16} = 3.4259\times$. Evaluated via eigenvalue check + history-permutation sensitivity in `L02`.
