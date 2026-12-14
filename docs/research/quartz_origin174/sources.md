# R02 — Primary Literature Audit, Assumptions & Counterexamples

## 1. Drift Watchdog
Checked against `15f3a1986a00d548d3da56dab8233b336e931aee` (`QUARTZ = Q-value Uncertainty-Adaptive Root-risk Tree search, Zero-tunable`); frozen spec intact (`88612c878d3d11f7...`).

## 2. Primary Source -> QUARTZ Variable -> Failure Counterexample Matrix

| Primary Reference | Core Mathematical Assumption | QUARTZ Variable / Code Consumer | Explicit Breakdown Counterexample |
| :--- | :--- | :--- | :--- |
| **RFC 8259 §2** (`ws %x3A ws` name-separator grammar, https://www.rfc-editor.org/rfc/rfc8259#section-2) | Arbitrary JSON whitespace (`0x20, 0x09, 0x0A, 0x0D`) allowed both before and after `:` | `src/mcts_server_parsers.rs` (`jarr`/`jstr`/`jint`) & `src/mcts_server.rs` | `"board" : [1,1,0,-1,-1,0,0,0,0]` failed literal `""board":"` match, returning `vec![]` and silently playing occupied cell `0` (`[P0-01]`). |
| **Kocsis & Szepesvári (2006)**, *Bandit Based Monte-Carlo Planning* (https://doi.org/10.1007/11871842_29) | Asymptotic $N \to \infty$, i.i.d. stationary bounded payoffs | `MctsEngine` under `HardBudget(8000 us)` (`N = 40..180`) | Under finite $N=48$ on wide $K=220$ Gomoku15 with `fpu_reduction=0.0`, unvisited moves spray visits before any refutation depth is reached; cardinality-scaled FPU + Killer-Witness sieve needed. |
| **Hay et al. (2014)**, *Selecting Computations* (https://arxiv.org/abs/1408.2048) | Coherent Bayesian posterior over fixed latent $Q$, zero model misspecification | `ControllerState166::blended_voc` & `ObserverPrediction166` | Biased neural prior ($\hat{r}_0 = 0.05$) revised upward ($\hat{r}_1 = 0.40$) upon tactical discovery violates martingale coherence; requires lower-confidence risk reduction and conformal residual fallback. |
| **Dwork et al. (2015)**, *The Reusable Holdout* (https://doi.org/10.1126/science.aaa9375) | Holdout untouched by adaptive selection queries | `C06` exploratory selection vs `C07`/`C08` confirmatory panels | Optimizing hyperparameters or selecting heads after inspecting test metrics inflates false discovery exponentially in adaptive queries; once inspected for tuning, a panel becomes `DIAGNOSTIC_ONLY`. |
| **Agarwal et al. (2021)**, *Deep RL at the Edge of the Statistical Precipice* (https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) | Stratified multi-task aggregation respecting task/cluster hierarchy | 9 lanes $\to$ 7 equal-weight game families, paired openings | Pooling raw games treats color-swapped pair legs as independent Bernoulli trials (inflating apparent $N$ by up to $1+\rho = 1.5\times$) and lets 2-lane families (Othello, Gomoku) outweigh 1-lane families 2:1. |
| **Waudby-Smith & Ramdas (2024)**, *Estimating Means of Bounded Random Variables by Betting* (https://academic.oup.com/jrsssb/article/86/1/1/7043257) | Bounded observations $X_i \in [0, 1]$ with valid filtration / pre-registered spending | `R08` weighted Hoeffding sequential spending $\alpha_k = 0.05/[k(k+1)]$ | Plugging $\alpha=0.05$ into Berger IUT without controlling censoring, opening clustering, or peeking violates Type-I guarantee (`[P1-03]`). |
| **Game Rules Oracles** (FIDE Laws of Chess; Chinese Tromp-Taylor + PSK Go; RIF Renju) | Full state history (castling, EP, 50/75-move, 3/5-fold; ko/superko, passes, komi; Renju forbidden points) | `src/games/{chess,go,gomoku15}.rs`, `engines_and_server173.py` | Truncating Go9 at 64 plies and Chess at 60 plies censored `224/224` Go9 and `124/224` Chess games and falsely tallied them as draws (`[P1-01]`). |

## 3. Excluded Invalid Modeling Assumptions

1. Treating censored (`!is_terminal()`) games as `0.5` draws is strictly prohibited.
2. Treating color-swapped pair legs from the same opening as independent Bernoulli observations is prohibited.
3. Treating wall-clock-dependent rollouts as deterministic across unrelated CPU load states is prohibited (virtual-clock trace parity is separated from live wall-clock profiling).
4. Salvaged element: Origin165–173 exact game-rule implementations in `src/games/*`.
5. Novel construction: Assumption-Breakage Traceability Matrix linking each published theorem directly to a concrete Rust/Python violation witness and its executable negative test in `C01`.
