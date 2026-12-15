# R07 · Discriminating computation on recorded latency (attempt 1)

Data: the five v1.1.0 `latency110` records (`5cd79994` runs 1–3 at load about 17, `e02c7736`
final at load about 30, `e02c7736` quiet run 1 at load 13.2–21.6), 4,052 requests in total, plus
the R06 simulations. Script: `scripts/r07_pilot.py`; output: `pilot.json`. Counterfactual stated in
the output: changing the request-scope reserve from 0.6 ms to `r` shifts the request wall by
`−(r − 0.6)` ms. The records mix `quartz_prod` (even plies) and `fixed` (odd plies) without saying
which, so every rate below mixes both controllers.

## Findings

1. **Static 600 µs reserve (P8).** Worst-lane exceedance of the request wall 0.042 / 0.021 / 0.042
   in the three `5cd79994` runs, 0.159 at load 30 and 0.545 in quiet run 1; of the client RTT
   0.042 / 0.050 / 0.042, 0.271 and 0.727. The extra reserve that would have kept the worst lane
   at 0.05 in-sample is 0 ms in the first three runs, 2.95 ms at load 30 and 0.46 ms in quiet
   run 1. A static reserve large enough for every run would give up about 3 ms of the 8 ms search
   in every run.
2. **Calibrating on one run does not transfer.** A static reserve fitted on a `5cd79994` run gives
   client-RTT exceedance 0.25–0.27 at load 30 and 0.73 in quiet run 1.
3. **The non-search part of the request varies with the environment.** The median of
   `request − search` per lane is 0.02–0.30 ms in the `5cd79994` runs, 0.02–0.47 ms at load 30 and
   0.03–1.07 ms in quiet run 1 (same binary as the load-30 run). The quiet run had lower load but
   two to three times the overhead in every lane except tictactoe; gomoku7 reached 1.07 ms. Load
   average alone does not predict it.
4. **Online lane quantile (causal, level 0.97, 20-request maturity).** Worst-lane exceedance
   0.021 / 0.021 / 0.042 / 0.146 / 0.227 at a mean search loss of 0.11 / 0.06 / 0.23 / 0.84 /
   0.27 ms. It adapts, but too slowly for lanes with 32–48 requests: the first 20 requests of a
   lane run on the static reserve, which is where quiet run 1 lost gomoku7 (22.7%).
5. **Search scope (P_compat).** Worst-lane `search > 8 ms` share 0.100 / 0.044 / 0.021 / 0.167 /
   0.022; in-sample extra pad for 0.05: 0.13 / 0 / 0 / 0.75 / 0 ms. Block-level causes cannot be
   separated in these records (below).
6. **Leak detection.** The causal online policy passes; the oracle control (reserve set from the
   request's own latency) is flagged as leaking the future. An earlier version of the detector
   only perturbed requests after `k` and missed the oracle; the corrected detector perturbs
   request `k` itself and is asserted in the script.
7. **Generated cases (R06-02).** A pad sized for the heavy regime runs 0.59–0.92 of the ledger's
   simulations across regimes at no lower exceedance target.

## Not identifiable here, collected in C05

Per-block survival (block costs, stalls, GPU waits), the first stage (only per-lane counts of
block-0 overruns exist), the split of `request − search` into pre-search and post-search time,
and the controller of each request. `pilot.json` lists the fields C05 must record per request.

## New candidate

**K-R07 · in-request environment speed factor.** The pre-search time `P_k` of request `k` is known
before the search budget is fixed. If post-search time `Q_k` scales with the same environment
slowdown (finding 3), the reserve can be `r_k = max(r_min, q̂_Q · P_k / P̂_ref)`: conditioned on
evidence from the request itself, with no maturity wait. Parent: K-R04-04. Falsification: C05
shows that `Q_k` and `P_k` are not positively associated within a run, or the factor does not
lower exceedance at equal search loss in C08.
