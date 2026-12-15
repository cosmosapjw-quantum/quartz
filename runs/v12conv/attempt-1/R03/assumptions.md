# R03 · Assumptions, quantities and counterexamples (attempt 1)

Inputs: `R01/contract.json`, `R02/lineage.jsonl`, the v1.1.0 quiet-window run 1 records
(`quiet_rerun_1/c04run/attempt-1/C04/parity.json`, `quiet_rerun_1/latency110.json`), the Origin174
arena pairs (`c08_arena_a3/arena_pairs174.jsonl`, read-only). Numbers are produced by
`scripts/r03_numbers.py` into `r03_numbers.json` unless a record or a code location is named next
to them; nothing is quoted from memory.

Status words: **observed** (measured in a cited record), **derived** (follows from stated
assumptions by the argument given), **assumed** (needed, not yet tested), **tested** (checked
numerically here or in R06).

## 1. Quantities and clocks

All server times are monotonic nanoseconds (`Instant`), reported in ms in the protocol. For one
move request we write

| symbol | meaning | where it is measured |
|---|---|---|
| `t_recv` | request line read by the server | `RequestTiming110::resolve` |
| `S` | search wall: `run_coevol_search_ex` start to return (`wall_ms`) | `SearchRunStats166.total_wall_ns` |
| `P` | pre-search: parse, position construction, validation | not reported today |
| `Q` | post-search work up to the point where `request_wall_ms` is read | not reported today |
| `W` | server request wall `= P + S + Q` (`request_wall_ms`) | `mcts_server.rs`, before serialization |
| `Z` | serialization, write, transport, client read | not reported today |
| `T` | client RTT, client clock from just before the write to the full response line | harness |
| `B` | budget, 8,000,000 ns | request field `budget_us` |

**Correction to R01 (`time_axes.server_request`).** R01 describes `request_wall_ms` as running
"from reading the request line to writing the response". The code reads the clock while the
response object is still being built (`mcts_server.rs`, `request_wall_ns` before
`serde_json::to_string` and the write), so `W` excludes serialization and the write; both fall
into `Z`, hence into `T − W`. Observed in quiet run 1: `T − W` has p50 0.060 ms, p95 0.139 ms,
max 1.66 ms (search scope, 408 requests). The R01 definition is amended here; no measurement was
taken under the old wording.

In search scope the clause `hard_budget_8ms_all_9_lanes_p95_us_max` concerns `S` only. In
request scope the server sets `search_budget = B − P_spent − reserve` (reserve 600 µs by
default), so `W ≤ B` requires `S + Q ≤ B − P_spent`, and the reserve must cover `Q` and the
search overshoot together. Observed in quiet run 1 (request scope, 410 requests):
`W − S = P + Q` has p50 0.494 ms, p95 1.014 ms, max 2.14 ms. The split into `P` and `Q` is not
identifiable from these records; C05 must log server offsets for parse end, position built,
search start, search end, response built and write end.

## 2. What each claim needs

- **Per-block quantile ≠ per-request quantile.** A rule that keeps each block within its own 95%
  cost quantile bounds nothing about the request, which is a sum of blocks (counterexample A).
- **Per-request p95 ≠ risk budget.** A p95 over a finite sample estimates a population quantile;
  a guarantee needs either a conditional bound with a summed risk budget (R05) or a confirmatory
  test on independent units (§5).
- **Equal time ≠ equal work.** At equal wall time a faster implementation runs more simulations,
  so strength differences mix speed and policy. Decision identity (class A) is tested at equal
  work (virtual clock, fixed blocks); strength (G01) at equal time. Neither substitutes for the
  other, and a latency gain obtained by running fewer simulations is not a speed gain.

## 3. Counterexamples

**A · Two blocks (derived, tested).** Two independent blocks each cost 9 ms with probability 0.05
and 1 ms otherwise; both run. Each block is within its 95% quantile (1 ms) with probability 0.95,
yet `Pr(total > 8 ms) = 1 − 0.95² = 0.0975`. For `k` such blocks the request risk is
`1 − 0.95^k`: 0.05, 0.0975, 0.1426, 0.1855, 0.2262 for k = 1…5. Per-block 95% control therefore
says nothing about the request p95 once more than one block can cross the deadline.

**B · Dropped slow requests (derived).** If requests slower than a timeout never return and are
removed from the denominator, the observed exceedance rate is `(p − p_to)/(1 − p_to)`. With a
true rate `p = 0.08` and `p_to = 0.04` timed out, the observed rate is 0.0417 < 0.05: a failing
system passes. Timeouts and errors stay in every denominator (R01 testing rules) and count as
exceedances.

**C · The mandatory first stage (observed).** Before any in-loop guard can act, a request runs the
stage-0 GPU prefetch (one Tier-1 call for the root, then a Tier-12 batch when
`should_allow_stage0_tier12_174` allows it; both are blocking reads from the GPU worker process)
and block 0 (at least two simulations, `run_block_guarded_min`). The in-loop guards (pads of
250/380 µs between blocks and 180/340 µs inside a block) only act after block 0. In quiet run 1
the serial `go9_cn` lane had 2 of 24 requests above 8 ms and both were block-0 overruns; the
arena harness had 2 more in `gomoku15_omok` (side B). G_PROD_04 failed on these (4 overruns
against a limit of 0, and the gomoku-family p95 of 8117.6 µs). Any bound of the form
`Pr(S > B) ≤ α` must contain a separate term `α₀ = Pr(first stage > B − r)` and that term is not
controlled by the in-loop pads. **Assumed** cause, to be checked in C05 with per-request
`prefetch0_ms`/`block0_ms`: the GPU worker is a CPU process (Python), so its reply latency under
CPU load 13–22 includes its own scheduling delay.

**D · Dependent requests break the zero-failure rule (tested).** With 9 lanes and independent
Bernoulli exceedances, zero exceedances in `n` requests per lane bounds every lane's rate below
5% at familywise level 0.05 when `9·0.95^n ≤ 0.05`, i.e. `n ≥ 102` (0.05062 at 101, 0.04809 at
102). Now let load follow a two-state chain (loaded share 0.2, mean run 500 requests) with
exceedance rate 0.25 when loaded and 0 when quiet; the marginal rate is exactly 0.05. A window of
102 consecutive requests shows zero exceedances with probability 0.760 (20,000 simulated windows,
seed 2026121500) instead of `0.95^102 = 0.0053`. Consecutive plies, one GPU-load episode or one
server process are therefore not independent trials; the resampling unit is the block (R01), and
the zero-failure rule is used only for independent blocks.

**E · Repeated looks (derived).** Re-running a fixed-sample p95 test after each new batch until
it passes inflates the error rate towards 1 as the number of looks grows. Repeated looks use a
confidence sequence whose assumptions hold, or an alpha-spending plan fixed in R10.

## 4. Mechanisms that make costs dependent or biased

- **Cache and TT state.** The GPU cache (8,192 entries) and the TT survive between requests of one
  server unless `clear_cache` is sent; later plies of a game are cheaper. Block costs within a
  request depend on how many priors are cached. Warm and cold servers are separate conditions.
- **GPU waits.** GPU calls are synchronous pipe or Unix-socket round trips to a worker process. A
  call's latency = encode + send + worker scheduling + GPU queue + reply parse. CPU load raises
  the worker scheduling term even when the GPU is idle; another GPU process raises the queue
  term. The EMA estimates (`tier1_ema_ns`, `tier12_ema_ns`, weights 65/35) adapt within a few
  calls, so they lag regime changes by construction.
- **Censoring by the guard.** The current guard stops before blocks it predicts to be expensive,
  so the cost sample near the deadline is censored: costs of blocks that were never started are
  not observed. Quantiles fitted to executed blocks under-represent the states where the policy
  stopped early. C05 logs the predicted cost and the decision for every decision point, executed
  or not.
- **Selection of windows.** The quiet-window rule tests the load only at the start. In quiet run 1
  the 1-minute load went from 13.2 to 21.6 during the 89 s run. Load bands are assigned per
  block from the 5 s trace (R01), not from the start value.
- **Sub-sampled summaries.** Fields such as `first2_openings_*` are subsets chosen by position;
  they are descriptive and never enter a decision.

## 5. Information timing

At a decision point `t` the controller may use only `F_t`: elapsed time `d_t`, the costs of
completed blocks and calls of this and earlier requests, the server-side load state already
sampled, and static properties of the position. Client-side intervals (`Z`, `T − W`) are not in
`F_t`; they enter as post-hoc labels or as a conservative constant bound. The terminal cost `Q`
is subtracted once: either inside the reserve or inside the bound, never both. A control that
uses the request's own final latency (or any later quantity) to set its reserve is leaking the
future and is rejected in R07.

## 6. Non-inferiority margin for O5 and its power

O5 judges the candidate against v1.1.0 with the same evaluator and budget. The margin 0.02 in
family-macro score corresponds to −13.9 Elo (`−400·log10(1/0.48 − 1)`). The v1.1.0 controller
effect against Fixed over the primary GPU suites has a minimum macro score of 0.597
(`reanalysis_arena174_v110.json`, `g_prod_06_inputs_v110`), so a loss of at most 0.02 keeps most
of that effect. Projected from the Origin174 colour-swapped pair
variances (gen2 suite; combo suite in brackets), 96 pairs per lane give a macro standard error of
0.0094 (0.0099), a one-sided 95% margin of 0.0155 (0.0163), and power 0.69 (0.65) when the true
score is exactly 0.50. A one-in-three chance of an unresolved result at true equality is too
high for a release decision, so **O5 is amended before any game is played**: 192 openings per
lane (3,456 games), which halves the variance (standard error 0.0066 (0.0070), power 0.91 (0.89)
at 0.50 by the same projection). Lanes with fewer distinct openings than 192 repeat openings, and
the opening is the cluster in every interval. The decision rule (lower bound ≥ 0.48) is
unchanged.

## 7. Assumption register

| id | statement | status | checked in |
|---|---|---|---|
| A1 | server clocks are monotonic and comparable within one process | assumed | C05 |
| A2 | `W` excludes serialization and write | observed (code) | §1 |
| A3 | block costs are conditionally independent given `F_t` within a request | assumed, doubtful under load episodes | R06 |
| A4 | an upper bound `u_t` with `Pr(C_t > u_t | F_t) ≤ α_t` exists and can be estimated | assumed | R05, R07 |
| A5 | stage-0 GPU latency is the main cause of block-0 overruns | assumed | C05 |
| A6 | requests in different blocks (time windows of R01) are independent | assumed; blocks separated by the 5 s load trace | C08 |
| A7 | colour-swapped pair variance of gen2 suites transfers to candidate vs v1.1.0 | assumed (proxy) | G01 |
| A8 | `T − W` is small (p95 0.14 ms) and stable | observed in one run | C08 |

## 8. New candidate

**K-R03 · first-stage deadline contract.** Parent: Origin172/173 stage-0 prefetch and the
mandatory block 0. New element: the first stage gets its own risk term `α₀` and a time-out
fallback (a bounded wait on the GPU reply, then CPU-only search with the late reply drained into
the cache, and a legal move from the best available prior when even two simulations cannot
finish). Removed failure: block-0 overruns that no in-loop guard can prevent. Expected effect:
block-0 overruns 0 under load bands low and shared, at the price of fewer GPU priors in the
affected requests. Falsification: C05 traces show that block-0 overruns are not caused by the
stage-0 wait, or C08 shows overruns with the fallback active.
