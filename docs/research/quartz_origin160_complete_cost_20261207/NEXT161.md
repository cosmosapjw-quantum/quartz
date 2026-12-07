# Origin161 contract (handoff from Origin160)

Date: 2026-12-07 (KST). Parent for Origin161: the published Origin160 FINAL_ATTESTATION head of
`research/quartz-origin160-complete-cost-20261207` (see `FINAL_ATTESTATION160.json`), MathHarness
`MATHHARNESS160.json` (SHA in the attestation), 1,151 retained contexts (1,131 inherited, 20 from the
Origin159 final materialization) plus the Origin160 contexts materialized at C10.

## Fixed starting facts (evidence in `EVIDENCE160.json`)

1. **Package V is value-identical and lowers complete iteration CPU.** Deadline polling (θ = ½),
   clock-free fresh observer with root by path id, deterministic interner hasher and the feature
   bucket table give the Origin159 decisions on 10,304/10,304 identity queries (C02). Paired CPU
   ratio V off / V on: 1.450 [1.421, 1.480] at N = 128, 1.219 at N = 32, marginal per iteration
   1.723 (C05); control 0.999. Enable with `QUARTZ160_V=1`; it is the default for every Origin161
   search. At equal CPU it buys 1.1× (Go 19×19) to 5.9× (TicTacToe) more iterations; a decision gain
   is resolved only for width 2 at N = 32 (−0.0165 [−0.0305, −0.0030] typed regret).
2. **Width against a comparator that is not overfitted.** With calibration early stopping the
   held-out loss order is width 32 < 16 < 8 < 4 < 2 at every row count (C04), and the early-stopped
   width 32 beats every smaller width at N = 32 by 0.003–0.008 typed regret on test roots; at
   N = 128 no difference is resolved (C07). Doubling rows (2,048 → 4,096) did not close either gap.
   Origin159's "small is as good" (M1) came from the overfitted fixed-epoch width-32 comparator.
3. **Per-lane frontier.** The fixed-sequence selection (rows 4,096) picks width < 32 in 14/23 lanes;
   13/14 pass held-out validation (gomoku7 fails at width 16). The selection roots overlap the rows
   that chose the early-stopping epoch (C07 defect 1).
4. **Root minimum.** With `QUARTZ160_ROOT_MINIMUM=1` no CPU-budget query ended initialization-only
   (0/8,832; Origin159 79) and every cell reached N_k/2 (C08). The deadline controller lets 37/8,832
   queries exceed 1.5× budget (max 14.7×, Go 5×5 and 13×13) because the forced first interval sets
   q̄ from one cheap simulation (C08 defect).
5. **Retired directions.** The truncated teacher selector agrees with the full-schedule argmin in
   22–43% of cases (C04; prediction (vii) refuted) and the calibrated prior temperature has no
   held-out effect (C06). Both stay as reserves, not as default components.
6. **Equal-CPU games.** At C(32) per move, package V beats the Origin159 program with the same model:
   0.574 [0.545, 0.602] (1,692 completed games). The C07 width meets the 0.45 margin against the
   early-stopped width 32 (0.520 [0.491, 0.549]; lanes with width < 32 only 0.508 [0.474, 0.541]).
   In gravity_connect4 and TicTacToe the per-query entry segment is of the size of the budget, so
   realized CPU per move is 1.6–5.6× the budget there (C09 §3).
7. **P2** (Gomoku7 ≥ 30% full-NN evaluation reduction with the original preregistered
   noninferiority) remains unresolved and unpromoted.

## Directions for Origin161 (structural, not tuning)

* **J. Deadline controller without an unrepresentative first interval.** The forced root-minimum
  interval must not set q̄; q̄ comes from the entry CPU until a scheduled interval of at least two
  simulations is observed (C08 §3). The same overshoot appears without the root minimum in Go 13×13
  games (1.13–1.16× budget, C09). Acceptance: decision identity at fixed N; on the C08 panel zero
  initialization-only queries, reach ≥ 0.95, at most 0.1% of queries above 1.5× budget and none above
  3×.
* **K. Per-query entry cost at value identity.** After package V the fixed part of a query (state
  open, the 20 MB transposition-table reservation, model bind) decides small lanes: the C05 Hex 5×5
  anomaly and the C09 overshoot in gravity_connect4/TicTacToe. Reuse the reservation across queries
  with a generation counter and bind each model once per process. Acceptance: identical decisions on
  the C02 panel; paired entry-segment CPU (q50, q99) by lane; equal-CPU games in the two smallest lanes
  within 1.2× budget on both sides.
* **L. Next complete-cost share from a fresh profile.** Repeat the R01 perf breakdown on the V-on
  program (23 lanes) and attack the largest remaining share (TT, allocation, history or rules) with a
  value-identical change, judged as C02 + C05 (identity panel, paired κ, control arm).
* **M. Frontier without shared selection rows and with closed testing.** Stop on calibration rows
  disjoint from the width-selection roots (C07 defect 1); test every width with a step-down
  procedure instead of stopping at the first failure; report bytes and bind CPU next to regret;
  validate on test roots and in equal-CPU games whose per-move budget holds (K).
* **N. The N = 32 gap of small students against an early-stopped comparator.** Distil small
  students from the early-stopped width-32 student (its outputs on the training rows and on
  additional unlabelled positions) instead of only from 512-iteration search targets. Acceptance:
  test-root upper bound of width h − width 32 ≤ δ = 0.010 at N = 32 and N = 128 with both arms early
  stopped on disjoint rows.

Reserves (not default components): truncated teacher selector (C04), prior temperature and
width-specific c_puct (C06/R07), hierarchical family frontier (C07).

## Compute plan

Origin160 used 21,543 CPU-s of native science compute (forecast 26,345–33,275) and 1,424 s of GPU
training; publication and backup 16.2 CPU-s (86 s wall) over 20 checkpoints. An Origin161 of the same
size should stay below the 40,000 CPU-s cap; the R10-type forecast must be redone from the Origin160
receipts before C01.

## Unchanged rules

Ordinary interior PUCT; typed units (evaluations, CPU, bytes, strength, learning loss) kept apart;
oracle, unmatched compute and external evaluators as diagnostics; one score per (candidate,
namespace, unit, resource contract); per-stage Git commit, push, bundle, raw manifest; backup cost
typed apart from scientific compute; no stage reported complete without its check; no proxy or
micro-optimisation promoted to P2.
