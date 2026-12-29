# R04 — Non-Overlapping Request Timing, Right-Censoring & Multi-Peer Isolation

## 1. Exact Non-Overlapping Phase Accounting & Survival Hazard
For $D_{\text{rtt}} = 8{,}000\,\mu\text{s}$, $R = 1{,}250\,\mu\text{s}$, work budget is $D_{\text{work}} = t_{\text{recv}} + 6{,}750\,\mu\text{s}$ (`reserve_us` subtracted **once**).
Conditional residual exceedance for an in-flight call at elapsed $u$ is $P(T > u + v \mid T > u, \mathcal{F}) = S(u+v)/S(u)$.

## 2. Right-Censoring Manski Extremes & Mandatory-Segment Impossibility
Suppose 95 completed calls average `300 us` and 5 optional calls were cancelled at `1,200 us` with hard timeout cap `65,000 us`:
- Lower Manski bound (completes immediately on cancel): `345 us`
- Upper Manski bound (hits hard cap): `3535 us`
Completed-only mean (`300 us`) severely underestimates true tail cost.
- **Mandatory-Only Overrun**: $150 + 6{,}800 + 1{,}500 + 100 = 8550\,\mu\text{s} > 8{,}000\,\mu\text{s}$. Dropping all optional blocks cannot fix mandatory-segment stalls (v1.2 `1,620.660 ms` spike); transport deadline propagation is mandatory.
- **Union Bound Counterexample** (`C1e19019341`): two independent `0.05` blocks give $1 - 0.95^2 = 39/400 = 0.0975 > 0.05$.

## 3. New Proposition (`H-R04-PEER-ISOLATION`)
**Multi-Peer Earliest-Deadline-Isolation & Non-Blocking Queue Admission**:
With dedicated per-lane `AF_UNIX` `SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC` worker connections, deadline-bounded `try_lock_for(dl - now)`, absolute monotonic `poll()` timeouts, and pre-cache-commit `now >= dl` rejection:
1. Cross-lane head-of-line socket wait is identically `0` when workers run independent sockets (a hung peer A cannot block peer B's reads/writes).
2. Worst-case mandatory fault teardown is bounded by $D_{\text{fault}} + \epsilon_{\text{poll}} < 100\,\text{ms}$ (verified in `D03` with both scripted and real CUDA workers).
