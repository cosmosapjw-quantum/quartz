# R03 — Root Simple Regret Derivation & 2-Block Complementarity

## 1. Setup & Scope
Let $\theta_a \in [-1,1]$ be the latent expected utility (current-player perspective) of root action $a$ under a fixed continuation strategy, $\mathcal{F}_t$ the observable search prefix, and $\mu_{ta} = E[\theta_a \mid \mathcal{F}_t]$.
Bayes selection is $b_t^* = \arg\max_a \mu_{ta}$ with deterministic tie-breaking.

$$R_t^* = E[\max_a \theta_a \mid \mathcal{F}_t] - \max_a \mu_{ta}.$$

## 2. One-Step Non-Negativity (Kernel-Proved)
For observation operator $c$ chosen $\mathcal{F}_t$-measurably (or independently randomized) with invariant latent $\theta$ and consistent conditional expectations:

$$g_t(c) = R_t^* - E[R_{t+c}^* \mid \mathcal{F}_t, c] = E[\max_a \mu_{t+c,a} \mid \mathcal{F}_t, c] - \max_a \mu_{ta} \ge 0.$$

- **MathHarness Lean 4 Proof**: `C7a9430a31a` (`mh_7a9430a31a5ffb02`, `PROVED_FORMAL_KERNEL`) certifies Jensen convexity of $\max$ for $p \in [0,1]$.
- **Actual Decision Rule Loss**: For realized action $b_t$ with $\delta_t = \max_a \mu_{ta} - \mu_{t,b_t} \ge 0$, expected loss reduction is
  $g_t(c) + \delta_t - E[\delta_{t+c} \mid \mathcal{F}_t, c]$, which **can be negative** (exact counterexample: $1/2 + 0 - 1 = -1/2$).
- **Validity Boundary**: When self-play training or dynamic expansion changes the continuation policy itself, the invariant-$\theta$ premise fails and must be re-tested empirically.

## 3. Exact Finite Counterexamples (`fractions.Fraction`)
| Tree | Pre-obs Risk | 1-bit Risk (a) | 1-bit Risk (b) | 2-bit Risk (a,b) | Wrong Action (a,b) | 2-bit Gain/Cost |
|---|---|---|---|---|---|---|
| Shared XOR (`S`) | `1/2` | `1/2` | `1/2` | `0` | `1` | `1/4` |
| Independent (`I`) | `1/2` | `0` | `1/2` | `0` | — | `1/4` |

Both trees share identical initial gap (`0`) and prior entropy (`ln 2`), yet myopic 1-step stopping halts prematurely on XOR while 2-block lookahead resolves it completely.

## 4. New Hypothesis (`H-R03-COMP-CENS`)
**Censored Deadline-Adjusted 2-Block Complementarity**: Compare three mathematically distinct actions under a hard wall-clock deadline $D_{call} = D_{work} - H_{rem}$: (0) stop optional calls immediately (static P8), (1) one optional block, (2) two coupled optional blocks, each gated by conditional upper-quantile cost $u_j$ rather than mean cost. Zero game-ID parameters; zero teacher/oracle features at runtime.

## 5. Exact Discrimination Test
Paired snapshots on TTT and solvable Othello6 endgames (matching gap, entropy, remaining budget) contrasting shared-branch vs independent-branch continuations with isolated clones (`M03`/`G03`).
