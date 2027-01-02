# P1 Zero-Hyperparameter Multi-Party Elo Evaluator Lineage & Proofs

## 1. Git History Lineage

| Era | Commit | Module | Salvaged Mechanism | Defect Eliminated |
|---|---|---|---|---|
| Legacy Glicko-2 | `15f3a198` | `quartz/evaluation.py` §1 | Period-based rating concept | Order/chunk dependence, arbitrary `tau=0.5`, `rd0=350`, RD inflation/deflation drift |
| Regularized BT-MLE | `aa2e1332` | `quartz/elo.py` | Order/chunk-invariant sufficient stats, Fisher pinv, 3-cycle curl | Tunable `edge_prior=0.5` pseudo-games (fabricating finite ratings on 100%-0% sweeps), `ridge=1e-6`, normal fixed-sample `PromotionGate(threshold=0.55, min_games=200)` |
| Sequential Internal Elo | `7c837eac` | `tools/v13/a5_elo.py` | Exact paired color-swapped openings + dyadic bounded-mixture e-process (`RISK=1/20`) | Limited to 1v1 comparisons vs single `gen_0` |
| Panel Elo + Stability | `4378d2b8` / `2b6c790c` / `f2a2c200` | `quartz/panel_elo.py`, `quartz/stability.py` | Common opening blocks across `{random, initial, incumbent}`, leave-one-out envelope | Fixed 3-opponent descriptive diagnostic only; no multi-party graph solver, no anchor covariance propagation, no promotion authority |
| Rapid Human & SF1000 | `5a202371` / `38f216c9` / `d969015d` | `quartz/chess_rapid.py`, `quartz/chess_stockfish.py` | Strict separation of `human_elo=null` vs Stockfish CCRL/UCI_Elo anchor (`SF19` calibrated) | Single external opponent cutoff only |
| **P1 Unified (v1.3.0)** | Current | **`quartz/multiparty_elo.py`** | Exact unpenalized Ford (1957) SCC BT-MLE + Gauss-Markov anchor covariance propagation + Hodge/curl/deviance + anytime-valid sequential promotion with anti-cycling guard | **Zero tunable evaluator hyperparameters** |

## 2. Exact Mathematical Guarantees

1. **Zero Tunable Knobs**: Fundamental logistic slope $\beta = \frac{\ln 10}{400}$ is fixed. `k_factor = None`, `edge_prior = 0.0`, `ridge = 0.0`, `draw_parameter = None`, `arbitrary_anchor_weights = False`.
2. **Existence & Uniqueness (Ford 1957)**: Partitioning the directed dominance graph $D$ ($u \to v \iff S_{uv} > 0$) into Tarjan SCCs guarantees that inside every non-trivial SCC $S$, the unpenalized logistic log-likelihood $\ell(\theta)$ is strictly concave on $\mathbf{1}^\top \theta = 0$ and possesses a unique finite MLE $\hat{\theta}$. Complete separation ($S_{uv} \in \{0, N_{uv}\}$) becomes an acyclic cut between SCCs rather than a fake pseudo-game rating, paired with exact finite bounded-mixture e-process bounds.
3. **Graph Disconnection**: Undirected connected components isolate unlinked subgraphs (`comparable = False`, `delta_elo = None`).
4. **Anti-Inflation / Anti-Deflation & Anchor Uncertainty**:
   Given anchor vector $\mu_A$ with calibration covariance $\Sigma_{\text{anc}}$ and internal Fisher covariance $\Sigma_{\text{int}}$, $V_A = \Sigma_{\text{int}, AA} + \Sigma_{\text{anc}}$. The unique minimum-variance unbiased translation is $\hat{b} = w^{*\top}(\mu_A - \hat{R}_A)$ with $\mathbf{1}^\top w^* = 1$, minimizing $w^\top V_A w$ (using the exact nullspace projection when $\mathbf{1} \in \ker(V_A)$, e.g., all SCC nodes are exact zero-variance anchors). Propagated covariance is:
   $$\Sigma_{\text{cal}} = T \Sigma_{\text{int}} T^\top + (w^{*\top} \Sigma_{\text{anc}} w^*) \mathbf{1}\mathbf{1}^\top, \quad T = I - \mathbf{1} w^{*\top} E_A.$$
   Anchor drift is audited via $\chi^2 = r^\top V_A^+ r$ (`df = |A| - 1`).
5. **Sequential Error Spending & Anti-Cycling**:
   At registered checkpoint $k$, $\alpha_k = \frac{1/20}{2 k (k+1)}$ yields $\sum_{k=1}^\infty 2 \alpha_k = \frac{1}{20}$ by union bound over infinitely many looks. Promotion requires BOTH `lower_score(candidate vs incumbent) > 0.5` AND paired fixed-panel contrast `lower_delta >= 0.0` (blocking RPS cycling $C \succ B \succ A \succ C$).
6. **Scale Separation**: `internal_panel_elo`, `external_calibrated_elo`, and `human_elo` (always `None` in `multiparty_elo.py`) remain strictly separated.
