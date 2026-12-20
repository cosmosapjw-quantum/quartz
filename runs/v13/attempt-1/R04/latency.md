# R04 — Non-Overlapping Request Timing, Censoring & Conditional Upper Bounds

## 1. Exact Non-Overlapping Decomposition (P8 `bin_io_fast_unix`)
For request arrival $t_{\text{recv}}$ (host `CLOCK_MONOTONIC` ns), target RTT $D_{\text{rtt}} = 8{,}000\,\mu\text{s}$, reserve $R = 1{,}250\,\mu\text{s}$:

$$D_{\text{work}} = t_{\text{recv}} + (8{,}000 - 1{,}250)\,\mu\text{s} = t_{\text{recv}} + 6{,}750\,\mu\text{s}.$$

`reserve_us` is subtracted **exactly once** (never double-subtracted). Disjoint wall-time phases:
1. $T_{\text{parse}}$: JSON line read, strict RFC 8259 parse, position construction
2. $T_{\text{pf0,root}}$: Mandatory root evaluator call (lock + connect/hello if cold + write + worker queue + CUDA H2D/graph/D2H + read + atomic validate + cache commit)
3. $T_{\text{pf0,t12}}$: Optional Stage-0 Tier-12 children prefetch (gated by $D_{\text{call}} = D_{\text{work}} - H_{\text{rem}}$)
4. $T_{\text{blk0}}$: Mandatory first MCTS block (API 1.1 contract; `block0_overrun` tracked separately)
5. $\sum_k T_{\text{opt},k}$: Optional CPU/PV-frontier blocks gated by $D_{\text{call}}$
6. $T_{\text{reply}}$: Final move legality check, next-state apply, JSON serialize & stdout flush

## 2. Conditional Residual Hazard & Right-Censoring
For an in-flight call at elapsed time $u$ with survival function $S(u) = P(T > u \mid \mathcal{F})$ and $S(u) > 0$:

$$P(T > u + v \mid T > u, \mathcal{F}) = \frac{S(u + v)}{S(u)}.$$

Under heavy tails (e.g. host scheduling preemption or CUDA contention causing the 1.62 s v1.2 stall), conditional residual waiting time **exceeds** the unconditional mean. Training cost predictors only on *completed* non-cancelled calls introduces survivorship bias; cancelled calls are logged as right-censored $(c_i, \delta_i=0)$ and checked against Manski worst-case bounds and uncensored dev traces.

## 3. Predictable-Stopping Union Bound & Counterexample
If $A_j$ is $\mathcal{F}_j$-measurable (decided *before* launching segment $j$) and $P(T_j > u_j \mid \mathcal{F}_j, A_j) \le \alpha_j$, then:

$$P(\exists j: A_j, T_j > u_j) \le E\!\left[\sum_j \mathbf{1}_{A_j} \alpha_j\right].$$

- **MathHarness SOS Certificate**: `C1e19019341` (`PROVED_EXACT_CERTIFICATE`) proves $a + b - ab \le a + b$ for $a,b \in [0,1]$.
- **Two-Block Counterexample**: Two independent blocks each with $\alpha_1 = \alpha_2 = 0.05$ yield $P(\text{any miss}) = 1 - 0.95^2 = 0.0975 = 39/400 > 0.05$.
- **Mandatory-Segment Impossibility**: If mandatory $T_{\text{parse}} + T_{\text{pf0,root}} + T_{\text{blk0}} + T_{\text{reply}} > 8\,\text{ms}$ (as in v1.2 `gomoku15_omok` 1.62 s spike), dropping optional blocks alone **cannot** meet 8 ms; transport/deadline propagation (`D02`) and host/worker isolation (`D03`) are strictly necessary.
- **No Infinite-Horizon Guarantee**: Empirical p95 $\le 8\,\text{ms}$ and 0 observed $>100\,\text{ms}$ spikes in finite confirmation certify performance under tested host/load contracts only, never an OS hard-real-time guarantee.

## 4. New Hypothesis (`H-R04-EXACT-DEADLINE`)
Propagating absolute monotonic deadline $D_{\text{call}}$ across lock/write/partial-read/worker queue and isolating late replies prevents cascading multi-second stalls and cuts shared-load $>8\,\text{ms}$ exceedance from v1.2 levels to $\le 0.05$ without dropping mandatory root GPU evaluations.
