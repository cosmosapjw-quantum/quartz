# ADV94 economics and adversarial comparison — 2026-11-30

## Authority and scope

Read-only continuation of the previous thread: Origin94 frozen base
49bcdb61d66e0129dd45611632a518ee325ca705, ADV94 parent
ba910fa0f2a74621ba07362e87013dc60c010104. Original worktree
quartz_origin77_context_20261129 has uncommitted prior-thread artifacts; do not
overwrite or merge those in place. No algorithm, checkpoint, native binary,
production default, or training policy is changed.

Inherited: 816 terminal games (576 small NN; 240 Rapfi), 6,758 move rows,
48 extra matched-root diagnostics; 257,593 physical calls. 112 forced-first-move
continuations, 652 move rows, 10,892 calls. Full inherited analyze.py replay
recomputed byte-identical RESULTS.json SHA256
6fad4eb10501c3e404caee6fe77c16a3a123bdb97c1dc4a0a6d6bb0aaf1bfc6d.
New: 240 terminal Rapfi games, 3,756 rows, 246,408 calls on exactly the same
48 families (48 B96/B96 controls, 96 Q96/B96, 96 B96/B128). Every new game
passed full legal/terminal/receipt auditgame during execution. All shard hashes
locked; raw data preserved. Combined 1,056 terminal games plus 112
counterfactual continuations; 514,893 metered evaluator calls, including
diagnostic roots. No new independent family claim for the follow-up.

The plan freezes evaluator assets/checkpoint, engine binary, opening family
and stratum, colors and seeds. Small-NN 7x7 K4 has 64 families x three
checkpoints x both roles (384 candidate games); Rapfi 15x15 freestyle has
48 families x both roles per policy (96). Eight deliberately enriched,
engine-blind strata are NOT estimates of natural game occupancy. B/B mirror
seats supply costs (not the opponent seat on a divergent trajectory).
Family bootstrap is marginal and exploratory, not simultaneous or general
noninferiority. CPU and wall timing are shared-host measurements.

## Results

| Policy / baseline | W/D/L | score | calls/own move Q / B | CPU ms/own move Q / B | wall ms/own move Q / B |
|---|---:|---:|---:|---:|---:|
| COMPACT_GEOM / B32 | 288/3/93 | .753906 | .150 / 16.0342 | .6353 / 45.7557 | .6271 / 45.3326 |
| Q64 / B128 | 47/1/48 | .494792 | 35.3992 / 82.1683 | 12.5625 / 20.9195 | 12.4272 / 20.8129 |
| Q96 / B128 | 45/0/51 | .468750 | 47.6985 / 82.1683 | 13.2341 / 20.9195 | 13.0847 / 20.8129 |
| Q96 / B96 | 47/2/47 | .500000 | 54.1838 / 68.0226 | 14.8144 / 17.7000 | 14.5995 / 17.5828 |
| B96 / B128 | 45/0/51 | .468750 | 62.4774 / 82.1683 | 12.7824 / 20.9195 | 12.5236 / 20.8129 |

Q96/B96 same cap: calls/move -20.3445%, CPU/move -16.3028%,
wall/move -16.9669%, calls/game -16.0361%, CPU/game -11.7758%.
Paired family resampling (8,000 replicates) yields score difference [0,0]
because every sampled family has paired score sum at parity. This is a
degenerate empirical distribution, not a universal equality or zero true
uncertainty. Call difference/game [-127.2953,-59.1867], CPU ms/game
[-28.4297,-7.9781], wall ms/game [-31.1323,-7.9397]. Q96/B128 and B96/B128
same winner in 96/96 matched games, identical full histories in 44/96.
Original root diagnostic: B96 and B128 same move in 48/48, Q96 and B96
same in 47/48. The equal-cap test isolates improvement more convincingly
than the B128-only comparison. Native B64 unsupported; equal-cap Q64
effect remains unresolved.

Q64 - Q96 versus B128: paired score difference +.0260417
[ -.0104167, .0677083 ]; calls/game -67.2083 [-139.4516,18.8904];
CPU ms/game +2.3097 [-30.3399,53.2891]; wall ms/game +2.3333
[-30.0887,52.8656]. Q64 is point-preferred for call economy and score, not
established dominance across all resource prices. B96/B128 timing is from
the added run compared to inherited B128 mirrors, so cross-run host load
can confound the CPU contrast.

## Mechanisms, failures, and utility

COMPACT_GEOM uses 162 calls over 1,080 own moves; 677 CERTIFICATE and
251 PARTIAL47 moves use zero calls (85.93% total), 152 CAP moves use calls.
Immediate win, single mandatory block, own fork root recommendations
match baseline on every eligible root (24/24 per category in NN; 6/6
in Rapfi). Direct forced moves are not evidence for improved controller
selection. Need proof-matched MCTS and prior-only controls before attributing
the 99% saving to probabilistic acquisition. Geometric proof computation
is included in CPU time, not free. The 7x7 K4 quiet_late stratum needed
98,816 admission attempts for 8 families; its composition is highly
selected and not a natural frequency estimate.

Small-NN quiet mid/late first-root loss under fixed B32 continuation:
11 cases across 7 unique histories. Inherited PROOF_DIAGNOSIS independently
replays interval/forcing certificates: all 7 selected moves [1,1] with
forcing verified within 7. Do not relabel these as invalid proofs. A
minimax certificate needs an executing continuation to realize it; the
B32 rollout is policy-relative. One actual whole-policy loss in quiet_late
(id26, CAP, paid zero-visit, Q one call vs B33) is a distinct acquisition
case. Retain IDs and receipts instead of averaging them away.

Rapfi opponent_fork Q64/Q96 both .416667 (12 games/arm), both lose the
same first-divergence family id45; Q96 center_open .333333, quiet_late
.416667. The Q96 vs B96 follow-up has .5 in every stratum; this is an
observed budget/continuation interaction, not an established universal
causal mechanism. Extra cap alone did not rescue opponent_fork. Root-only
counterfactuals in Rapfi: 3 distinct alternates and zero payoff differences;
later divergence/occupancy is the main diagnostic target here.

Own-decision wall p95 (ms): GEOM/B32 3.841/131.070; Q64/B128
36.672/45.334; Q96/B128 28.786/45.334; Q96/B96 39.207/40.266.
Same-cap paid-only p95 Q96/B96 41.971/41.526; tail advantage is not
established. Own-move and own-game cost are different estimands, do not
use fewer calls per move as the sole deployment metric. No GPU batching,
energy, peak memory, service concurrency, absolute money cost or
production-strength Elo measured.

Let s=score and c=mean own physical calls/game; Y=2s-1, and
U(lambda)=Y+lambda*(c_B-c_Q). This is a dimensionless, price-conditioned
utility, not measured currency. Price from inherited contract: NN .01,
Rapfi .002 per call. Net: GEOM .99171875, Q64 .638, Q96 .4515,
Q96/B96 .1806667, B96/B128 .2928958. Break-even call prices against B128
at point estimates: Q64 3.21295e-5, Q96 2.43191e-4, B96 3.51720e-4.
For CPU-ms pricing instead, Q64 1.88035e-4, Q96 1.08305e-3;
Q96/B96 equal-score point estimate has positive savings for any nonnegative
price (strictly positive price gives positive point utility).
Do not add call and time charges blindly if time already prices calls.
Calibrate opportunity cost on deployment hardware and evaluate full
score/resource Pareto frontier and tail latency.

## Classification

* Implementation-verified scoped: inherited raw replay byte identity,
  new actual native tournament and per-game audit, exact locked input/output
  hashes, same-cap and B96-only controls.
* Empirically supported on this challenge panel: retain COMPACT_GEOM,
  keep Q64 as call-economy incumbent, retain Q96 as same-cap control.
  GEOM strengths dominated by zero-NN routes; Rapfi improvements materially
  smaller when cap is matched.
* Unresolved: proof-matched baseline attribution, Q64 same-cap control,
  natural occupancy, full NI vs legacy A1, fixed wall budget, real hardware
  energy/batching, cross-engine and 15x15 transfer.
* Environment failures preserved: system Python lacks torch; cog01 venv
  lacks numpy. Correct existing kinetic33 environment used for native
  follow-up. No engine change or dependency installation.

Source: inherited PLAN.json, RESULTS.json, PROOF_DIAGNOSIS.json,
NN/RAPFI/CF locks; SAMECAP_PLAN.json, SAMECAP_LOCK.json,
ECONOMICS_WITH_SAMECAP.json and audit logs. Raw receipts in verified local
backup; frozen binaries/checkpoints use original registered paths.
