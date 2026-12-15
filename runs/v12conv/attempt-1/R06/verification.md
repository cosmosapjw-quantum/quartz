# R06 · Independent numerical verification (attempt 1)

`scripts/r06_sim.py` is written apart from the derivation: it simulates requests (lognormal compute
per simulation, lognormal stalls, three load regimes, bounded first stage, terminal cost) and
checks each claim of R03/R05 against the simulated exceedance. Seeds come from the R01 diagnostic
range. Results: `counterexamples.json`; regression fixtures: `fixtures_r06.json`.

| check | claim | result | verdict |
|---|---|---|---|
| R06-01 | Proposition 1 with a valid survival keeps `Pr(L > B) ≤ 0.05` | exceedance 0.0039 / 0.0360 / 0.0385 (low / shared / heavy) | holds |
| R06-02 | a pad sized for the loaded tail loses simulations at low load | pad 3,000 µs needed for heavy ≤ 0.04; ledger runs 1.68× / 1.61× / 1.09× the pad's simulations with exceedance ≤ 0.0382 | holds |
| R06-03 | under-estimation adds the summed under-estimation to the risk | stale low-regime survival in the heavy regime: exceedance 0.221 vs true survival spent 0.227 | holds |
| R06-04 | the ledger survives a load switch inside a request | switch after 120 steps, survival not updated: exceedance 0.199 | counterexample |
| R06-05 | a per-step 95% quantile rule bounds the request | exceedance 0.0534 (shared) | counterexample |
| R06-06 | K-R01: a betting CS on raw request exceedances keeps its level | false rejection 0.23 on raw requests, 0.035 on separated block means | fails on raw requests |
| R06-07 | ACI long-run bound when the most conservative action can miss | long-run error 0.050 for irreducible rates 0, 0.01, 0.03; 0.080 at 0.08 | holds only below the target |
| R06-08 | repeated looks control false passes | false pass 0.601 at true exceedance 0.06 | counterexample |
| R06-09 | locked-decision stop never changes the pick | 0 changes in 3,284 locked cases with a valid bound; 3,242 of 6,701 with a halved bound | holds with an upper bound only |
| R06-10 | Proposition 2 (per-lane risk account) | exceedance share 0.0500 at mean budget 0.0500 | holds |

## Withdrawn or narrowed guarantees

- **K-R01 on raw requests is withdrawn.** The betting confidence sequence assumes a constant
  conditional mean; dependent requests break it (R06-06). Its valid scope: means of blocks that
  are separated in time, each block one unit. This is the unit R01 already prescribes.
- **The ledger needs within-request state.** Proposition 1 holds only if `β_t` bounds the
  survival given everything seen so far; a survival that ignores a stall observed in the same
  request is not such a bound (R06-04). K-R04-02 (stall state from thread CPU time) is therefore
  a requirement of K-R04-01, not an optional refinement.
- **ACI feedback** is valid as a long-run calibration device only while the irreducible miss rate
  (misses that occur even at the most conservative setting) is below the target (R06-07). The
  run reports that rate separately.
- **Locked-decision stop** is exact only with an upper bound on the remaining simulations
  (R06-09). The bound uses half of the smallest per-simulation cost seen in the request; equal
  leaders are never locked.
- **Per-step quantiles and repeated looks** stay excluded as decision rules (R06-05, R06-08).

## New candidate

**K-R06 · leak-free online evaluation harness.** Every policy evaluated on recorded or simulated
traces is run causally (decision for request `k` from requests `< k` only) and passes a
permutation test: permuting requests after `k` must not change decisions up to `k`. Parent:
v1.1.0 `latency110.py` summaries and the R03 timing rules. Falsification: a policy that passes
the test but whose decisions depend on later data in a code review (C09).
