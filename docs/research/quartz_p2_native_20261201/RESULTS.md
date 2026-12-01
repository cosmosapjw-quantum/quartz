# P2 rebuild: results (2026-12-01)

All numbers come from the per-game JSONL in `evidence/` (gzip) and are
recomputed by `scripts/p2/p2report.py`, `scripts/p2/p2analyze.py`,
`scripts/p2/counterfactual_sh.py`, `scripts/p2/compare_runs.py` and
`scripts/p2/reanalyze_foundry960.py`.  Claim status uses the contract
vocabulary (Established, Literature-supported, Derived, Numerically checked,
Implementation-verified, Empirically supported, Conjectural, Refuted,
Unresolved, Blocked).

Benchmark (unchanged across sections unless stated): Gomoku 7x7, the locked
NN7 evaluator bank (checkpoints 41, 101, 211; SHA-256 in `PREREG.json`),
`A1_legacy_base` rebuilt by `scripts/controller_sweep.py` (manifest
`d7963b7859d8d84a` at 64 iterations: 4 threads, batch 8, adaptive virtual
loss, VOC halt), Python NN cache disabled so logical evaluator calls equal
physical forward rows, 315 D4-canonical 2-ply openings split by hash into
dev (106) and confirm (209), every opening played with colours swapped for
every checkpoint.  Uncertainty: cluster bootstrap over openings (both colours
and all checkpoints of an opening resampled together).  "ratio" is
(X NN evaluations per X move) / (Y NN evaluations per Y move) over the same
games; "ub95" its one-sided 95% upper bound; "lb95" the one-sided 95% lower
bound of X's score.  Elo differences are the logistic transform of the score
and its interval.

## At a glance

* Pre-registered P2 test on the confirm split (`C3L@64` vs `A1@64`, 1,254
  games, locked NN7 bank): NN evaluations 0.681 of A1's (ub95 0.687 <=
  0.70), score 0.931 (lb95 0.919 > 0.45).  **P2 literal achieved.**
* The NN7 evaluator is uninformative on tactics, so on this bank NN search
  has little decision value: `C3@1` (4.9% of A1's NN cost) scores 0.951 and
  budget cuts of A1 itself are non-inferior on the pooled bank (confirm S2:
  `A1@32` 0.479, lb95 0.455, at 0.539 of the cost).  The
  benchmark rewards replacing NN search by exact computation; it cannot
  show better allocation of NN search.
* With a tactically literate evaluator (EXIT1, exploratory): a budget cut
  loses (`A1@32` 0.430), the certificate controller saves 31% at equal
  strength (0.490, lb95 0.468; cost ub95 0.701), and with decided leaves
  added (`C3LI@64`) it saves 40% and is stronger (0.549, lb95 0.525).
* Pre-registered held-out test with EXIT1 (`PREREG_HELDOUT.json`, frozen
  before the games; 300 openings that no earlier game reached, 600 games):
  `C3LI@64` vs `A1@64` uses 0.484 of A1's NN evaluations (ub95 0.500) and
  0.53 of its CPU per move, score 0.553 (lb95 0.527).  **Achieved**, on a
  benchmark that discriminates: halving A1's budget loses (0.415, lb95
  0.392).  One evaluator, one game, CPU costs.
* The exact lock is decision-preserving (80/80 identical serial games) and
  saves 22% serially, about 1% in A1's virtual-loss configuration (7% with
  EXIT1).
* Mutation M1 (exact values at decided leaves inside the tree, exploratory,
  development split): `I@64` scores 0.981 at 0.722 of A1's NN cost, and
  combined with the root certificates and the lock `C3LI@64` scores 0.987 at
  0.654.
* The engine's pre-existing halt-only metareasoning (KL-LUCB and KG stops),
  sized for the 64-visit cap, almost never halts on NN7 and plays like a
  fixed cap.
* Foundry 960-game factorial: 320 distinct games; its non-inferiority claim
  does not survive the opening-level analysis.

## 1. Benchmark integrity

| Check | Result | Status |
|---|---|---|
| A1 path | `quartz` NNSearchClient -> Rust `search_nn`, original `controller_sweep` constructors; physical forward rows recorded by a torch pre-hook equal `evaluator_calls` in every move record | Implementation-verified |
| Determinism of the serial path | `A1_t1@64` vs `A1_t1@64`, model 101, 40 dev openings x 2 colours, run twice: 80/80 games identical move by move, identical evaluator calls (31,689 per side) | Empirically supported |
| Censoring | server restarts after the pre-existing 120 s search stall are recorded per move (`server_restart`); counts are listed per comparison below; no game was dropped, no illegal move occurred | Implementation-verified |
| Whole-study receipts (`evidence/integrity.json`) | 29,568 recorded games (27,924 paired benchmark games, 1,644 EXIT1 training self-play games) with 324,651 move records: 0 illegal moves; physical NN rows equal the engine's evaluator calls in every move record; 29 censored searches (none in the held-out runs) | Implementation-verified |
| Machine load | host shared with unrelated jobs (load average 30-90 on 24 threads during the runs); NN counts are unaffected, CPU and wall times are paired within games but noisy | — |

## 2. Exact, decision-preserving stopping (family 1: lock)

Proposition 2 (`THEORY.md`) says the exact budget lock never changes the
emitted move.  In the deterministic serial configuration this is visible at
the level of whole games:

| Comparison (model 101, 40 dev openings x 2 colours) | identical games | NN evaluations, lock side / A1 | saving |
|---|---|---|---|
| `L_t1@64` vs A1 replay (`A1_t1@64` run 1) | 80 / 80 | 24,677 / 31,689 | 22.1% |

In the P2 reference configuration (4 threads, batch 8, adaptive virtual loss)
the same lock saves almost nothing: virtual loss spreads root visits, so the
leader rarely becomes unreachable before the budget ends.

| Measure (dev split, 3 checkpoints) | value |
|---|---|
| `L@64` vs `A1@64`, 636 games | score 0.511 [0.472, 0.549]; ratio 0.996 [0.989, 1.004] |
| lock halts among L's searched moves | 443 of 4,443 (316 reported as stop reason `Unknown`, which is the lock halt: `meta.lock_stopped = true` in all 316) |
| same-position saving on A1's own searches (shadow) | 0.9% of NN evaluations (2.6% of visits; the difference is terminal visits) |

Status: lock semantics Derived + Implementation-verified (unit test and 80
identical games); saving 22% serial / about 1% in A1's parallel
configuration Empirically supported.  The zero-VOC stopping lever alone
cannot deliver P2 on the reference configuration.

## 3. Headroom diagnosis (shadow certificates inside unmodified A1)

`SH@64` is A1 plus analysis-only certificate telemetry (`meta_cert = 8`,
never acted on).  On 4,395 searched A1 moves (dev, 636 games):

| Certificate kind | A1 moves | A1 NN evaluations spent there | A1 chose the certified move |
|---|---|---|---|
| Win (immediate) | 296 | 6,207 | always (same first-legal-win rule) |
| Win3 (3-ply forced win) | 1,186 | 80,484 | 69 (6%) played a forced win |
| Block (unique non-losing move) | 247 | 16,458 | 8 (3%) |
| Lost (every move loses at once) | 83 | 5,338 | n/a |
| none | 2,583 | 175,550 | — |

Evaluator check (`scripts/p2/probe_history.py`, 402 positions per model):
prior mass on the unique block / immediate win equals the uniform baseline
(0.029 vs 0.029; 0.036-0.037 vs 0.036) under the training-time history
encoding, the engine's encoding and a t=0-only encoding.  Status: Empirically
supported.  An independent pure-Python replay confirmed the opponent won on
the next ply in 115 of 118 sampled block positions where A1 did not block
(`scripts/p2/audit_blocks.py`).

Same-position counterfactual cost (`scripts/p2/counterfactual_sh.py`; what
each controller would spend on exactly A1's positions, cluster bootstrap over
openings):

| Controller | NN evaluations relative to A1 [95% CI] |
|---|---|
| L (lock only) | 0.991 [0.991, 0.992] |
| C3 (certificates incl. Win3) | 0.618 [0.600, 0.636] |
| C3L | 0.615 [0.598, 0.634] |

This removes the composition effect of head-to-head games (a stronger arm
reaches different, shorter games).  Status: Derived from recorded searches
(exact for certificates; the lock part assumes evaluations accrue uniformly
over visits).

## 4. Development split, head-to-head against A1@64 (family 2: certificate-first computation selection)

106 dev openings x 2 colours x 3 checkpoints = 636 games per row.  CPU per
move is Rust server CPU plus Python CPU (which contains the NN forward
passes); "restarts" counts censored searches (pre-existing stall, both sides).

| X vs Y | games | score X [95% CI] | lb95 | Elo X-Y [95% CI] | NN evals/move X / Y | ratio [95% CI] | ub95 | CPU ms/move X / Y | NN evals/game X / Y | restarts |
|---|---|---|---|---|---|---|---|---|---|---|
| SH@64 vs A1@64 (null) | 636 | 0.465 [0.434, 0.498] | 0.439 | -24 [-46, -1] | 64.6 / 64.2 | 1.006 [0.998, 1.013] | 1.013 | 171 / 170 | 447 / 446 | 0 |
| PUCT@64 vs A1@64 | 636 | 0.516 [0.476, 0.558] | 0.481 | +11 [-16, +41] | 63.7 / 64.6 | 0.986 [0.980, 0.992] | 0.991 | 183 / 185 | 435 / 440 | 2 |
| L@64 vs A1@64 | 636 | 0.511 [0.472, 0.549] | 0.478 | +8 [-20, +34] | 64.3 / 64.5 | 0.996 [0.989, 1.004] | 1.002 | 176 / 175 | 449 / 450 | 0 |
| C@64 vs A1@64 | 636 | 0.832 [0.803, 0.860] | 0.808 | +278 [+245, +315] | 55.0 / 66.6 | 0.826 [0.819, 0.833] | 0.832 | 146 / 177 | 450 / 523 | 0 |
| CL@64 vs A1@64 | 636 | 0.810 [0.783, 0.836] | 0.786 | +252 [+223, +284] | 54.8 / 66.4 | 0.825 [0.818, 0.833] | 0.832 | 155 / 188 | 434 / 505 | 0 |
| C3@64 vs A1@64 | 636 | 0.940 [0.920, 0.959] | 0.923 | +479 [+424, +548] | 45.4 / 67.2 | 0.676 [0.667, 0.686] | 0.684 | 127 / 188 | 272 / 372 | 1 |
| C3L@64 vs A1@64 | 636 | 0.934 [0.914, 0.953] | 0.917 | +460 [+410, +522] | 45.6 / 67.1 | 0.680 [0.670, 0.689] | 0.687 | 118 / 174 | 272 / 372 | 0 |
| A1@32 vs A1@64 | 636 | 0.484 [0.448, 0.520] | 0.453 | -11 [-36, +14] | 34.7 / 64.4 | 0.538 [0.535, 0.542] | 0.541 | 103 / 177 | 237 / 441 | 0 |

Per checkpoint (the bank is three fixed evaluators, not a sample of
evaluators, so these rows show heterogeneity rather than a variance
component):

| X vs Y | model | score X [95% CI] | ratio [95% CI] | ub95 |
|---|---|---|---|---|
| C3L@64 vs A1@64 | 41 | 0.934 [0.896, 0.967] | 0.726 [0.711, 0.740] | 0.738 |
| C3L@64 vs A1@64 | 101 | 0.920 [0.882, 0.953] | 0.631 [0.610, 0.651] | 0.647 |
| C3L@64 vs A1@64 | 211 | 0.948 [0.915, 0.976] | 0.669 [0.650, 0.686] | 0.683 |
| C@64 vs A1@64 | 41 / 101 / 211 | 0.863 / 0.797 / 0.835 | 0.832 / 0.829 / 0.817 | — |
| A1@32 vs A1@64 | 41 | 0.542 [0.476, 0.613] | 0.533 [0.527, 0.540] | 0.539 |
| A1@32 vs A1@64 | 101 | 0.396 [0.330, 0.462] | 0.546 [0.541, 0.553] | 0.552 |
| A1@32 vs A1@64 | 211 | 0.514 [0.448, 0.580] | 0.536 [0.528, 0.543] | 0.542 |

Readings (development data; they shaped `PREREG.json` and are not the
confirmatory test):

* The stopping-only arm `L` leaves A1's cost and strength unchanged, and
  A1's own VOC halt rarely stops before the cap: plain PUCT at the same cap
  uses 0.986 of A1's evaluations and is indistinguishable in strength.  The
  strength gap is produced by the certificate arms, and the
  3-ply Win3 proof is the larger part of it (C: +278 Elo at 0.83 cost; C3:
  +479 Elo at 0.68 cost).  The lock adds nothing on top (CL vs C, C3L vs C3).
* The cost criterion of P2 passes on the pooled bank (ub95 0.687) but not
  for checkpoint 41 alone (ub95 0.738): on that evaluator the games reach
  fewer certified positions.  Pooling over the bank was fixed in the
  pre-registration; the per-model spread is reported as a limitation.
* Hypothesis J: halving A1's budget is non-inferior on the pooled bank at
  the 0.05 margin (lb95 0.453) with a 46% saving, i.e. the literal P2 test
  can be passed without any metacontroller.  It is not uniform: checkpoint
  101 loses clearly at half budget (0.396 [0.330, 0.462]).
* The null comparison `SH@64` vs `A1@64` sits slightly below 0.5
  (0.465 [0.434, 0.498]).  Shadow mode does not alter search (the
  certificate is computed before the engine is built and never acted on),
  so this is either chance among eight development comparisons or an X/Y
  asymmetry of the runner; the confirmatory S1 comparison and an `A1@64` vs
  `A1@64` control (section 8) test this.

## 5. Budget frontier (development split, every arm against A1@64)

Same 636 dev games per row, opponent always `A1@64`; "ratio" is the arm's
NN evaluations per move over A1's in the same games.

| Arm | NN evals/move (A1) | ratio [95% CI] | ub95 | score [95% CI] | lb95 | Elo vs A1@64 [95% CI] | CPU ms/move (A1) |
|---|---|---|---|---|---|---|---|
| C3@1 | 3.2 (66.9) | 0.049 [0.048, 0.049] | 0.049 | 0.951 [0.936, 0.965] | 0.937 | +516 [+465, +578] | 20 (191) |
| C3L@16 | 12.9 (67.1) | 0.192 [0.189, 0.196] | 0.195 | 0.954 [0.939, 0.969] | 0.942 | +528 [+474, +595] | 49 (203) |
| A1@16 | 19.5 (64.6) | 0.302 [0.300, 0.304] | 0.304 | 0.513 [0.475, 0.552] | 0.480 | +9 [-17, +36] | 68 (184) |
| C3L@32 | 23.2 (67.1) | 0.345 [0.339, 0.352] | 0.351 | 0.940 [0.920, 0.958] | 0.925 | +479 [+424, +541] | 79 (210) |
| A1@32 | 34.7 (64.4) | 0.538 [0.535, 0.542] | 0.541 | 0.484 [0.448, 0.520] | 0.453 | -11 [-36, +14] | 103 (177) |
| C3L@64 | 45.6 (67.1) | 0.680 [0.670, 0.689] | 0.687 | 0.934 [0.914, 0.953] | 0.917 | +460 [+410, +522] | 118 (174) |
| PUCT@64 | 63.7 (64.6) | 0.986 [0.980, 0.992] | 0.991 | 0.516 [0.476, 0.558] | 0.481 | +11 [-16, +41] | 183 (185) |

Per checkpoint, score against A1@64 (per-checkpoint cost ratios lie within
0.05 of the pooled ratio; the largest spread is C3L@64, 0.631-0.726):

| Arm | model 41 | model 101 | model 211 |
|---|---|---|---|
| C3@1 | 0.986 [0.972, 1.000] | 0.910 [0.868, 0.948] | 0.958 [0.929, 0.981] |
| C3L@16 | 1.000 (212/212 points) | 0.896 [0.849, 0.939] | 0.967 [0.943, 0.991] |
| C3L@32 | 0.986 [0.967, 1.000] | 0.882 [0.835, 0.929] | 0.953 [0.925, 0.976] |
| C3L@64 | 0.934 [0.896, 0.967] | 0.920 [0.882, 0.953] | 0.948 [0.915, 0.976] |
| A1@32 | 0.542 [0.476, 0.613] | 0.396 [0.330, 0.462] | 0.514 [0.448, 0.580] |
| A1@16 | 0.670 [0.599, 0.736] | 0.363 [0.297, 0.429] | 0.505 [0.439, 0.566] |

Readings:

* Equal-strength cost.  The cheapest arm that is non-inferior to A1@64 is
  `C3@1`: exact probes followed by a single root search step, 4.9% of A1's
  NN evaluations and 10% of its CPU per move, and it wins 95% of the points.
  Every certificate arm dominates every A1 budget: it is cheaper and its
  score interval lies far above.
* Equal-budget strength.  At about half of A1's NN cost, `A1@32` plays at
  A1's level (0.484) while `C3L@32` (0.345 of the cost) scores 0.940.
* Pooling hides opposite budget effects.  `A1@16` is non-inferior to
  `A1@64` on the pooled bank (0.513, lb95 0.480) at 0.302 of the cost, i.e.
  it would pass the literal P2 test on development data, but only because
  checkpoint 41 plays better with less search (0.670) while checkpoint 101
  plays clearly worse (0.363).  The certificate arms win against every
  checkpoint separately (0.88-1.00), so their result is not a pooling
  artefact; a budget cut's is.
* On this evaluator the value of NN search beyond the certificates is
  small and not monotone in budget: checkpoint 41 plays best with the least
  search (C3L@16 took every point; C3L@64 0.934), checkpoint 101 is the
  only one where more search helps both A1 (A1@32 loses) and the
  certificate arms.  Head to head, `C3L@32` beats `C3L@64`:
  0.568 [0.533, 0.601] (+47 Elo [+23, +71]) at 0.513 of its NN cost; the
  effect comes from checkpoint 41 alone (0.717 [0.656, 0.778]; 101: 0.519
  [0.458, 0.580]; 211: 0.467 [0.406, 0.528]).  Explanation not established
  (a value head that misleads deeper search is one candidate): Unresolved.
* Consequence for P2 as a scientific test: the literal criterion (30% fewer
  NN evaluations at non-inferior play) is met by exact symbolic computation
  replacing uninformative NN search, with a margin so large that the
  benchmark no longer distinguishes better or worse allocation of NN
  computation.  See section 13.

## 6. Confirmatory test (frozen plan, `PREREG.json`)

The plan was committed and pushed (`2505be2b`, 2026-12-01 21:15 KST) before
any confirmatory-split game.  Runtime provenance: release binary
`d8d88bf8...` built from `8ce86ed`, whose Rust sources are identical to those
at `2505be2b` (`git diff --stat 8ce86ed 2505be2b -- src/` is empty); the
binary hash and the checkout head at queue start are in
`evidence/confirm/HEAD.txt`.  Runner changes after the freeze touched only
crash recovery (`461e6515`: follow a restarted server and record the
censoring) and added arms and a binary override (`6d79ea3d`); no arm,
metric or analysis step of the plan changed.  209 confirm openings x 2
colours x 3 checkpoints = 1,254 games per comparison.  The sample size was
fixed; progress counters and one interim tally of the primary (446 games,
mostly checkpoint 41) were looked at while it ran, and nothing was changed
as a result.

**Primary (P2-literal), `C3L@64` vs `A1@64`: achieved.**

| Endpoint | Estimate [95% CI] | One-sided bound | Criterion | Result |
|---|---|---|---|---|
| NN evaluations per move, X/Y | 0.681 [0.674, 0.689] | ub95 0.687 | <= 0.70 | pass |
| Score of X | 0.931 [0.918, 0.945] (1,168 W, 86 L) | lb95 0.919 | > 0.45 | pass |

Verdict file: `evidence/confirm/VERDICT_primary.json` (raw JSONL SHA-256
`5270ce8b...`).  Per checkpoint (descriptive; the plan pooled the bank):

| Checkpoint | games | score [95% CI] | ratio [95% CI] | ub95 | CPU ms/move X / Y |
|---|---|---|---|---|---|
| 41 | 418 | 0.943 [0.919, 0.964] | 0.724 [0.715, 0.734] | 0.732 | 94 / 129 |
| 101 | 418 | 0.902 [0.873, 0.928] | 0.634 [0.621, 0.648] | 0.646 | 146 / 230 |
| 211 | 418 | 0.950 [0.928, 0.969] | 0.672 [0.659, 0.685] | 0.683 | 153 / 226 |

As on the development split, the cost criterion holds for the pooled bank
and for checkpoints 101 and 211, not for checkpoint 41 alone.

Secondary comparisons (descriptive; they do not enter the verdict), same
1,254 confirm games each:

| ID | Comparison | score [95% CI] | lb95 | ratio [95% CI] | ub95 | restarts |
|---|---|---|---|---|---|---|
| S1-null | SH@64 vs A1@64 | 0.507 [0.480, 0.533] | 0.484 | 0.998 [0.993, 1.004] | 1.003 | 4 |
| S2-cheap-fixed | A1@32 vs A1@64 | 0.479 [0.450, 0.510] | 0.455 | 0.539 [0.536, 0.542] | 0.541 | 2 |
| S3-frontier | C3L@32 vs A1@64 | 0.952 [0.940, 0.963] | 0.943 | 0.345 [0.341, 0.350] | 0.349 | 1 |

S1 puts the null where it belongs (per checkpoint 0.510 / 0.522 / 0.490 for
41 / 101 / 211); the development value 0.465 was chance.  S2 replicates hypothesis J on
independent openings: halving A1's budget is non-inferior on the pooled bank
(lb95 0.455 > 0.45) with a 46% saving, so the literal P2 criterion is also
met by a plain budget cut, without any metacontroller.  It holds only in the
pool: per checkpoint the half budget scores 0.586 [0.541, 0.632] (41), 0.371
[0.321, 0.419] (101) and 0.481 [0.435, 0.526] (211), the same opposite
effects as on the development split.  The certificate controller, by
contrast, wins against every checkpoint (0.902-0.950).  S3: at half its
cap the certificate controller still wins 95% of the points at 0.345 of
A1's NN evaluations (per checkpoint 0.995 / 0.900 / 0.962 for 41 / 101 /
211, ratio 0.344-0.346); as a secondary it does not change the verdict,
and it shows that the pre-registered primary sat well inside the
controller's operating range rather than at its edge.

Same-position counterfactual on the confirm split (S1's shadow records,
8,744 A1 searches): C3L would spend 0.607 [0.594, 0.619] of A1's NN
evaluations on A1's own positions (C3 0.609, L 0.992); certified decisions:
Win3 2,444, Win 636, Block 475, Lost 153, holding 220,155 of A1's 562,515
NN evaluations (39%).

## 7. Mutation M1: decided-leaf certificates inside the tree

Development split, 636 games per row; both arms of every row ran on the M1
build (`6d79ea3d`, `CARGO_TARGET_DIR=target_m1`, SHA-256 `e2a60993...` in
`evidence/m1/BINARY.txt`, which also records the checkout head at queue
start, `19215736`, whose Rust sources are identical).  The meta unit tests
pass on this tree (9 of 9, `evidence/logs/test_meta_m1_first.log`).

| X vs Y (dev, M1 build) | games | score X [95% CI] | lb95 | Elo [95% CI] | NN evals/move X / Y | ratio [95% CI] | ub95 | CPU ms/move X / Y | restarts |
|---|---|---|---|---|---|---|---|---|---|
| A1@64 vs A1@64 (control) | 636 | 0.495 [0.459, 0.533] | 0.464 | -3 [-28, +23] | 64.5 / 64.4 | 1.001 [0.994, 1.009] | 1.008 | 165 / 165 | 1 |
| I@64 vs A1@64 | 636 | 0.981 [0.970, 0.991] | 0.973 | +686 [+605, +808] | 48.7 / 67.5 | 0.722 [0.713, 0.730] | 0.728 | 141 / 181 | 2 |
| C3LI@64 vs A1@64 | 636 | 0.987 [0.978, 0.995] | 0.980 | +758 [+659, +930] | 44.2 / 67.5 | 0.654 [0.646, 0.663] | 0.662 | 121 / 179 | 1 |
| C3LI@64 vs C3L@64 | 636 | 0.535 [0.494, 0.572] | 0.502 | +24 [-4, +51] | 45.0 / 43.3 | 1.038 [1.014, 1.064] | 1.058 | 125 / 115 | 1 |
| C3LI@32 vs A1@64 | 636 | 0.972 [0.959, 0.983] | 0.961 | +614 [+548, +702] | 22.7 / 67.5 | 0.337 [0.332, 0.342] | 0.342 | 74 / 192 | 0 |

* Decided-leaf certificates alone (`I@64`, no root certificate) lift A1
  from 0.5 to 0.981 [0.970, 0.991] against unmodified A1 (+686 Elo) and
  cut NN evaluations by 28%: one-ply terminal knowledge at the leaves lets
  the existing search find the wins and avoid the immediate losses that the
  NN7 prior cannot show, and a decided leaf costs no NN call.  On this
  evaluator that is a larger strength effect than the root certificates
  (`C3L@64` 0.934) at a smaller saving (0.722 against 0.680).

* Root certificates, lock and decided leaves together (`C3LI@64`) score
  0.987 [0.978, 0.995] against A1 (+758 Elo) at 0.654 of its NN
  evaluations, the cheapest and strongest 64-cap arm on this evaluator.
  Head to head, adding the decided leaves to `C3L@64` gains little:
  `C3LI@64` vs `C3L@64` 0.535 [0.494, 0.572] (+24 Elo, interval includes
  0) at a similar cost (1.038).  Against A1 the two mechanisms overlap: both
  repair the same blindness, at the root or one ply below.
* At half the cap `C3LI@32` keeps 0.972 [0.959, 0.983] at 0.337 of A1's
  cost, and the decided leaves lift the hardest checkpoint (101) from
  0.882 (`C3L@32`, section 5) to 0.953.
* With the EXIT1 evaluator (transfer design, section 9; both arms on the M1
  build): `C3LI@64` vs `A1@64` scores 0.549 [0.522, 0.576] (lb95 0.525,
  +34 Elo [+15, +53]) at 0.601 [0.588, 0.616] of A1's NN evaluations
  (ub95 0.612) and 0.64 of its CPU per move (67 vs 105 ms).  Unlike the root
  certificates alone (`C3L@64` 0.490 with EXIT1), the decided leaves add
  strength even when the evaluator already finds the one-ply tactics, and
  the arm meets both P2 criteria on this exploratory design.  The
  pre-registered held-out test of this finding is section 9b.

## 8. Controls and the engine's pre-existing metareasoning

All on the development split, 636 games per row, against `A1@64`.

| X vs A1@64 (dev) | games | score X [95% CI] | lb95 | ratio [95% CI] | ub95 | restarts |
|---|---|---|---|---|---|---|
| A1@64 (same arm both sides, M1 build) | 636 | 0.495 [0.459, 0.533] | 0.464 | 1.001 [0.994, 1.009] | 1.008 | 1 |
| FIX@64 | 636 | 0.502 [0.467, 0.538] | 0.472 | 0.957 [0.950, 0.964] | 0.963 | 4 |
| KLS@64, first attempt (min_total 200, never halts) | 636 | 0.469 [0.432, 0.503] | 0.439 | 0.963 [0.956, 0.969] | 0.968 | 0 |
| KLS@64, re-run (min_total 20) | 636 | 0.517 [0.476, 0.557] | 0.484 | 0.955 [0.947, 0.962] | 0.962 | 0 |
| KGS@64, re-run (min_total 20) | 636 | 0.505 [0.467, 0.541] | 0.472 | 0.956 [0.948, 0.963] | 0.962 | 0 |
| A3@64 (theory anchor: GatedRefresh, root-only shaping) | 636 | 0.473 [0.439, 0.509] | 0.443 | 1.007 [0.999, 1.014] | 1.013 | 1 |
| A4@64 (theory anchor: A3 + prior refresh rate 0.5, temperature 0) | 636 | 0.505 [0.465, 0.542] | 0.473 | 0.999 [0.992, 1.007] | 1.005 | 1 |

* Runner symmetry: `A1@64` vs `A1@64` (same binary, same configuration on
  both sides) scores 0.495 [0.459, 0.533], so the runner has no detectable X/Y
  asymmetry; the development null `SH@64` at 0.465 is therefore best read as
  chance among the eight development comparisons (the confirmatory S1
  null is in section 6).
* "Latest Quartz": the theory anchors of `controller_sweep.py`, built by the
  same constructor path as A1 (`p2bench_ext.py`), play at A1's level and
  cost on NN7: `A3@64` 0.473 [0.439, 0.509] at 1.007 of A1's NN
  evaluations, `A4@64` 0.505 [0.465, 0.542] at 0.999.  Neither changes the
  NN cost; A3's lower bound (0.443) misses the 0.05 non-inferiority margin
  while its interval contains 0.5, so its strength is undetermined at this
  sample, not shown to be worse.  The penalty-mode and prior-refresh
  variations that separate the historical anchors act on how visits are
  shaped, not on how many evaluations are bought, so on the P2 cost axis
  they coincide with A1.
* `FIX@64` (A1 shaping, fixed 64-visit cap through the ticket loop) plays
  at A1's level (0.502 [0.467, 0.538]) with 0.957 [0.950, 0.964] of its NN
  evaluations: A1's adaptive loop commits up to 67 visits with 4 threads and
  its VOC halt saves nothing measurable against a fixed cap.
* The two pre-existing halt-only policies attached through the engine
  hook.  First attempt (`queue_ext.sh`): the hook sizes a policy from the
  halt mode, which is `u32::MAX` under `halt_mode = fixed`, so both policies
  got `min_total = 200` and could not halt in a 64-visit search (the KL-LUCB
  arm ended all 4,484 of its decisions at the cap, i.e. it was a second
  `FIX@64` run, and its score differs from FIX's by noise), and the KG
  servers blocked on their undrained stderr pipe after 72 games (the
  engine prints one attachment line per search; kept as
  `evidence/ext/*.stalled_attempt1*`).  Second attempt (`queue_ext2.sh`,
  build `fda4adf3` with a `QUARTZ_KL_MIN_TOTAL` override, `min_total = 20`
  as `default_for_budget(64)` would give, server stderr to a log that also
  records the attachment): the KL-LUCB stop, now sized for the cap
  (`min_total = 20` confirmed in the attachment log for every search),
  still ended all 4,527 of its decisions at the cap and plays at A1's level
  (0.517) at FIX's cost (0.955): with NN7 values its confidence bounds never
  separate within 64 visits.  The KG stop halted 9 of 4,437 decisions early
  (earliest at 28 visits) and otherwise behaves like FIX (0.505 at 0.956);
  its cost term is measured wall time per iteration, so its rare halts also
  depend on machine load.  Neither policy can see that a
  position is tactically settled, so neither reaches the headroom that the
  certificates use.

## 9. Transfer study: a more tactically literate evaluator (exploratory)

Separate study, declared in `PREREG.json` as exploratory and never pooled
with the primary.  EXIT1 is a network of the NN7 architecture (64 filters x 4
blocks) trained from scratch by one round of expert iteration on 1,644
`C3L@64` self-play games (checkpoints 101 and 211 as search evaluators, all
315 openings; 14,756 positions, 8 D4 symmetries) with
`scripts/p2/exit_train.py`: recorded root visit distribution as policy target
(certified decisions are one-hot), game result as value target, 8 epochs,
AdamW 1e-3, SHA-256 `08e179a2...`.  The logged validation split shares
positions with training through the symmetries and is not a held-out
estimate.  Tactical literacy on 200 immediate-win and 200 must-block
positions from the development A1 games, under the engine's root encoding
that EXIT1 was trained on (`probe_models.py --engine-encoding`): the winning
move is EXIT1's top prior move in 84.5% of win positions (prior mass 0.815
vs uniform 0.037) and the unique block in 67% of must-block positions (mass
0.576 vs 0.029); NN7 checkpoint 101 under the same encoding stays at the
uniform level (0.038, 0.029).  The probe line printed by the queue used the
Python t=0-only encoding, under which EXIT1 is out of distribution and looks
uniform; it is kept in the evidence and not used.  Every arm then uses
EXIT1 as its evaluator; all 315 openings x 2 colours (630 games per row, one
evaluator).

| X vs A1@64 (EXIT1) | games | score X [95% CI] | lb95 | Elo [95% CI] | NN evals/move X / A1 | ratio [95% CI] | ub95 | CPU ms/move X / A1 | restarts |
|---|---|---|---|---|---|---|---|---|---|
| SH@64 (null) | 630 | 0.506 [0.484, 0.530] | 0.487 | +4 [-11, +21] | 54.1 / 54.2 | 0.998 [0.985, 1.010] | 1.008 | 116 / 116 | 0 |
| L@64 | 630 | 0.500 [0.471, 0.529] | 0.475 | 0 [-20, +20] | 50.9 / 54.7 | 0.931 [0.915, 0.947] | 0.944 | 105 / 111 | 3 |
| C3L@64 | 630 | 0.490 [0.465, 0.516] | 0.468 | -7 [-24, +11] | 37.4 / 54.3 | 0.689 [0.673, 0.704] | 0.701 | 77 / 114 | 0 |
| A1@32 | 630 | 0.430 [0.400, 0.459] | 0.405 | -49 [-70, -29] | 30.9 / 54.1 | 0.572 [0.564, 0.581] | 0.579 | 70 / 108 | 1 |
| C3L@32 | 630 | 0.406 [0.376, 0.438] | 0.381 | -66 [-88, -43] | 21.0 / 53.4 | 0.392 [0.382, 0.401] | 0.400 | 48 / 110 | 1 |
| C3L@16 | 630 | 0.437 [0.406, 0.468] | 0.410 | -44 [-66, -22] | 11.7 / 54.4 | 0.216 [0.211, 0.221] | 0.220 | 31 / 105 | 0 |
| C3@1 | 630 | 0.322 [0.290, 0.354] | 0.295 | -129 [-155, -105] | 3.1 / 53.3 | 0.058 [0.056, 0.059] | 0.059 | 18 / 111 | 0 |
| C3LI@64 (M1 build, both arms) | 630 | 0.549 [0.522, 0.576] | 0.525 | +34 [+15, +53] | 33.6 / 55.9 | 0.601 [0.588, 0.616] | 0.612 | 67 / 105 | 0 |

Shadow records of the null arm with EXIT1 (`SH@64` vs `A1@64`, 630 games,
score 0.506 [0.484, 0.530]): A1 now plays the unique block in 44 of 46
must-block positions and a forced win in 310 of 320 Win3 positions (3% and
6% with NN7), uses 54 NN evaluations per move instead of 64-67, and games
are shorter.  The same-position counterfactual on A1's own searches is
L 0.882 [0.877, 0.887], C3 0.707 [0.697, 0.718], C3L 0.676 [0.665, 0.686]
(ub95 0.685): with a competent prior the leader takes a larger share of the
visits and the exact lock starts to pay (12% instead of 1%, in the
direction the constant-share model predicts), and the certificates still
remove about 30%
of A1's NN calls, now mostly in positions where A1 would have chosen the
certified move anyway (Lost: 308 decisions, 15,247 A1 evaluations; Win3: 320
decisions, 17,457 evaluations).  That is the zero-VOC saving of Lemma 1 in
its pure form: computation that cannot change the decision.

Head to head with EXIT1 as the shared evaluator, `C3L@64` vs `A1@64`:
score 0.490 [0.465, 0.516] (lb95 0.468, non-inferior at the 0.05 margin;
Elo -7 [-24, +11]) at 0.689 [0.673, 0.704] of A1's NN evaluations (ub95
0.701) and 0.68 of its CPU per move.  With a tactically literate evaluator
the certificate controller therefore keeps about 31% of the saving and
gives up the strength gain, which is what Lemma 1 predicts when the
evaluator already finds the certified moves; the one-sided cost bound sits
0.001 above the 0.70 line, so even here the 30% threshold is met by the
point estimate but not by the bound.

The exact lock alone (`L@64` vs `A1@64` with EXIT1): score 0.500
[0.471, 0.529] at 0.931 [0.915, 0.947] of A1's NN evaluations (7% saving;
0.4% with NN7), in line with the leader-share model of THEORY.md section 2.

The budget control behaves differently: with EXIT1, `A1@32` vs
`A1@64` scores 0.430 [0.400, 0.459] (lb95 0.405, -49 Elo [-70, -29]) at
0.572 of the cost, so halving the budget is no longer non-inferior.  With
a competent evaluator the benchmark discriminates: a budget cut that saves
43% loses strength, while the certificate controller saves 31% at equal
strength.

Cutting the certificate controller's own budget is not free either:
`C3L@32` scores 0.406 [0.376, 0.438] (-66 Elo) at 0.392 of A1's cost and
`C3L@16` 0.437 [0.406, 0.468] (-44 Elo) at 0.216; neither is non-inferior.
`C3L@16` matches `A1@32` (0.430) at 38% of its NN cost, and `C3L@64` lies
above the straight line through `A1@32` and `A1@64` (0.449 expected at its
cost, 0.490 observed); the two `C3L` points below full budget do not order
monotonically (0.406 at 32, 0.437 at 16; intervals overlap).  With a
competent evaluator the controller's clear advantage is the zero-value
computation it skips at full budget; below that it trades strength for
cost, at a better rate than A1's own budget cut but with overlapping
intervals.

The cheapest arm shows the same reversal: `C3@1` (exact probes and a
single search step) scores 0.322 [0.290, 0.354] (-129 Elo) at 5.8% of A1's
cost with EXIT1, against 0.951 with NN7.  The value of NN search, and
therefore the room for a controller that allocates it, depends on the
evaluator; the NN7 bank is a degenerate point of that range.

Decided leaves with EXIT1 (`C3LI@64`, M1 build for both arms; appended to
the M1 queue at 22:16 KST after the NN7 development results of the M1 arms
had been seen; the only M1 arm run with EXIT1, so there was no selection
among EXIT1 variants):
0.549 [0.522, 0.576] against `A1@64` (lb95 0.525, so the interval lies
above 0.5, +34 Elo [+15, +53]) at 0.601 [0.588, 0.616] of A1's NN
evaluations (ub95 0.612) and 67 against 105 ms of CPU per move.  It is
the only arm of the transfer frontier that is both cheaper and stronger
than A1:

| Arm (EXIT1, vs A1@64) | ratio | ub95 | score [95% CI] | lb95 |
|---|---|---|---|---|
| C3@1 | 0.058 | 0.059 | 0.322 [0.290, 0.354] | 0.295 |
| C3L@16 | 0.216 | 0.220 | 0.437 [0.406, 0.468] | 0.410 |
| C3L@32 | 0.392 | 0.400 | 0.406 [0.376, 0.438] | 0.381 |
| A1@32 | 0.572 | 0.579 | 0.430 [0.400, 0.459] | 0.405 |
| C3LI@64 | 0.601 | 0.612 | 0.549 [0.522, 0.576] | 0.525 |
| C3L@64 | 0.689 | 0.701 | 0.490 [0.465, 0.516] | 0.468 |
| L@64 | 0.931 | 0.944 | 0.500 [0.471, 0.529] | 0.475 |

Equal-strength cost: the cheapest non-inferior arm is `C3LI@64` (0.601,
ub95 0.612), and it dominates `C3L@64` (cheaper, score interval strictly
above).  Equal-budget strength at the 64 cap: `C3LI@64` 0.549, `C3L@64`
0.490, `L@64` 0.500, `A1@64` 0.5 by definition.  Reading: with an
evaluator that already sees one-ply tactics, exact values deeper in the
tree still pay, both as saved NN calls (a decided leaf is never evaluated)
and as strength (a proven win or loss below the root is not averaged with
value-head estimates).  This was exploratory: the arm was chosen on NN7
development data, EXIT1 was trained on games from the same 315 openings,
and there was no frozen plan.  Section 9b tests it on held-out openings
under a plan frozen before the games.

## 9b. Held-out confirmatory test with EXIT1 (pre-registered)

Plan: `PREREG_HELDOUT.json`, committed and pushed in `9a97b1f9`
(2026-12-01 23:35 KST) before the first held-out game; the queue started at
23:36:10 and `evidence/heldout/HEAD.txt` records that commit with the
hashes of the binary, the opening file and the evaluator.  The test asks
whether the exploratory result of section 9 holds on openings that no
earlier run reached:

* Openings: 300 D4-canonical 4-ply positions (two stones each, black to
  move) drawn with seed 20261201 by `scripts/p2/heldout_openings.py`,
  excluding all 16,003 four-stone positions that occurred in any of the
  27,276 games recorded before the plan (every design, confirmation,
  transfer and comparator run, the EXIT1 training self-play and the failed
  attempts kept as evidence).  File SHA-256 `46efd7af...`, committed as
  `heldout_openings.json`.  Each opening is played with colours swapped:
  600 games per comparison.
* Evaluator EXIT1 (`08e179a2...`, unchanged); M1 build (`e2a60993...`) for
  every arm of every comparison; runner, endpoints, bootstrap seeds and the
  0.05 margin as in `PREREG.json`.
* Primary `C3LI@64` vs `A1@64`; four descriptive secondaries.

**Primary: achieved** (`evidence/heldout/VERDICT.json`, computed by
`scripts/p2/prereg_verdict_heldout.py`, which also checks the opening file,
evaluator and binary hashes of every run against the plan).

| Endpoint | Estimate [95% CI] | One-sided bound | Criterion | Result |
|---|---|---|---|---|
| NN evaluations per move, X/Y | 0.484 [0.466, 0.503] | ub95 0.500 | <= 0.70 | pass |
| Score of X | 0.553 [0.522, 0.583] (332 W, 268 L) | lb95 0.527 | > 0.45 | pass |

All five comparisons (EXIT1, held-out openings, M1 build, 600 games each):

| ID | X vs A1@64 | score X [95% CI] | lb95 | Elo [95% CI] | NN evals/move X / A1 | ratio [95% CI] | ub95 | CPU ms/move X / A1 | restarts |
|---|---|---|---|---|---|---|---|---|---|
| primary | C3LI@64 | 0.553 [0.522, 0.583] | 0.527 | +37 [+15, +58] | 26.2 / 54.1 | 0.484 [0.466, 0.503] | 0.500 | 48 / 91 | 0 |
| H1-replication | C3L@64 | 0.513 [0.488, 0.538] | 0.492 | +9 [-8, +27] | 31.4 / 53.0 | 0.593 [0.572, 0.614] | 0.610 | 49 / 84 | 0 |
| H2-cheap-fixed | A1@32 | 0.415 [0.387, 0.442] | 0.392 | -60 [-80, -41] | 30.0 / 51.7 | 0.580 [0.572, 0.589] | 0.588 | 54 / 81 | 0 |
| H3-null | A1@64 | 0.532 [0.503, 0.558] | 0.508 | +22 [+2, +41] | 52.2 / 53.3 | 0.979 [0.962, 0.996] | 0.993 | 84 / 85 | 0 |
| H4-mechanism | I@64 | 0.547 [0.520, 0.575] | 0.523 | +33 [+14, +53] | 29.3 / 54.1 | 0.542 [0.526, 0.557] | 0.555 | 57 / 85 | 0 |

Readings:

* The benchmark discriminates here.  Halving A1's budget saves 42% of the
  NN evaluations and loses clearly (0.415, lb95 0.392, -60 Elo), so the
  NN7 objection (a budget cut passes the same test, section 6, S2) does not
  apply: with this evaluator, NN search has decision value, and the
  controller keeps it while removing about half of the NN calls.
* The controller is cheaper and at least as strong.  `C3LI@64` uses 0.484
  of A1's NN evaluations and 0.53 of its CPU per move and scores 0.553; its
  interval lies above 0.5.  The point estimates of the exploratory study
  replicate (0.549 there, 0.553 here); the saving is larger on these
  openings (0.601 there, 0.484 here), so its size depends on the opening
  distribution: a root certificate settled 52% of `C3LI`'s moves here
  (1,072 of 2,069: Win 332, Win3 314, Lost 268, Block 158) against 43% in
  the transfer games (1,072 of 2,509), and the games are shorter (6.8
  against 7.9 plies after the opening).
* Mechanism.  Decided leaves alone (`I@64`) give most of both effects
  (0.547 at 0.542).  The root certificates and the lock add a further 6
  points of saving at the same strength (`C3LI@64` 0.484 vs `I@64` 0.542),
  and without decided leaves the root certificates keep the saving but not
  the strength gain (`C3L@64` 0.513 at 0.593, non-inferior, interval
  includes 0.5), as in section 9.
* The null comparison `A1@64` vs `A1@64` scores 0.532 [0.503, 0.558]; its
  interval narrowly excludes 0.5 (the evaluation-ratio difference, 0.979,
  points the same way as the score: a side heading for a win meets
  terminal nodes earlier and asks for fewer evaluations).
  Over the five null comparisons of this study (sections 4, 6, 8, 9 and
  here; 3,756 games) the X side scores 0.502, and the development null went
  the other way (0.465), so we read it as chance.  Sensitivity: subtracting
  the whole null deviation (0.032) from the primary leaves the
  non-inferiority bound at 0.495 > 0.45, so the P2 verdict does not depend
  on it; the superiority reading (interval above 0.5) would not survive
  such a correction and is not claimed.
* Scope.  One tactically literate evaluator, trained in this session on
  `C3L@64` self-play targets; one game (Gomoku 7x7, four in a row); the
  64-visit cap; CPU costs on a shared host; held-out openings are random
  4-ply placements, and later positions of a game can coincide with
  positions seen in design or training.  Status of "the controller meets P2
  against A1 with a competent evaluator": Empirically supported
  (pre-registered confirmatory test, one evaluator); generality across
  evaluators and games: Unresolved.

## 10. Computation economy beyond NN counts (P4)

Certificate cost, measured inside the server for every certified decision
(`meta.certificate.cpu_ns`, `probes`; dev runs `C3L@64` and `SH@64`):

| Kind | decisions | CPU median / p95 | terminal-semantics probes median / p95 |
|---|---|---|---|
| Win | 594 + 296 | 1 / 2 us | 9-14 / 28 |
| Block | 116 + 247 | 36-38 / 54 us | 1,400-1,480 / 1,800-1,890 |
| Lost | 42 + 83 | 32 / 42-45 us | 1,160-1,300 / 1,680-1,760 |
| Win3 | 495 + 1,186 | 74-77 / 138-145 us (max 1.6 ms) | 2,600-2,850 / 4,750-5,290 |

One A1 search costs about 170-210 ms of CPU for about 65 NN evaluations on
this host, i.e. roughly 2.6-3 ms per evaluation including tree work, so a
Win3 certificate costs a few percent of one NN evaluation.  End-to-end CPU
per move (Rust server + Python process, which contains the NN forward
passes) falls in proportion to the NN count: C3L@64 118 vs 174 ms (0.68),
C3L@32 79 vs 210 ms (0.38), C3L@16 49 vs 203 ms (0.24) on the development
split, paired within the same games.  Wall times move the same way but were
measured on a host shared with unrelated jobs (load average 30-90 on 24
threads) and are not used for claims.  Batching: both arms issue the same
batch shapes when they search (4 threads, batch 8); a certified decision
issues no batch.  GPU inference efficiency: Blocked (no usable CUDA device
on the host, see AUDIT.md section 4).  Memory: unchanged by construction
(certificates allocate nothing persistent; the M1 flag is one atomic bool in
the transposition table).  Status: Empirically supported (CPU), Blocked
(GPU).
## 11. Re-analysis of the foundry 960-game factorial

Details in `AUDIT.md` section 6.  The 960 games are 320 distinct games
replicated over three deterministic seeds, the training factor is a
behavioural no-op, and with the opening as the unit the runtime cell
(A01 stop council) scores 0.469 [0.313, 0.625] against its anchor (lower
bound 0.344 < 0.45) at 0.722 [0.674, 0.773] of the NN evaluations.  The
earlier non-inferiority claim is not supported; the compute reduction is.

## 12. Claim ledger

| # | Claim | Status | Evidence |
|---|---|---|---|
| 1 | Decision invariance implies zero value of further computation (Lemma 1) | Derived | THEORY.md section 2 |
| 2 | Exact budget lock never changes the emitted move (Prop. 2), for the serial, parallel-adaptive and ticket loops | Derived; Implementation-verified | `exact_lock_preserves_serial_quartz_decision`; 80/80 identical serial games |
| 3 | Lock saving: 22% (serial), about 1% (A1's 4-thread VL configuration); saving `1 - 1/(2f)` for leader share `f` | Empirically supported; Derived (idealised model) | section 2; THEORY.md section 2 |
| 4 | Win / Lost / Block / Win3 certificates are game-theoretically exact from terminal semantics (Prop. 3) | Derived; Implementation-verified | unit tests; 115/118 independent replay |
| 5 | NN7 checkpoints put uniform prior mass on certified moves | Empirically supported | probe_history (3 encodings, 402 positions per model) |
| 6 | A1@64 is tactically blind on NN7 (3% blocks, 6% forced wins) | Empirically supported | section 3 |
| 7 | Certificate-first selection: +460-530 Elo vs A1@64 at 5-68% of its NN cost (dev) | Empirically supported | sections 4-5 |
| 8 | P2 literal (C3L@64 vs A1@64, confirm split): ratio ub95 0.687 <= 0.70, score lb95 0.919 > 0.45 | Empirically supported (pre-registered confirmatory test passed) | section 6 |
| 9 | Halving A1's budget is non-inferior on the pooled NN7 bank (hypothesis J), through opposite per-checkpoint effects | Empirically supported (dev and confirm S2: 0.479, lb95 0.455, ratio 0.539); refuted with EXIT1 (0.430) | sections 4, 6, 9 |
| 10 | On NN7, more search can lower strength (C3L@32 beats C3L@64) | Empirically supported (dev); mechanism Unresolved | section 5 |
| 11 | Decided-leaf certificates inside the tree (M1): exact values from one-ply terminal semantics, no NN call for a decided leaf | Derived (Prop. 4); Implementation-verified; Empirically supported (NN7 dev 0.981 at 0.722; EXIT1 transfer and held-out, rows 18-19) | sections 7, 9, 9b |
| 12 | The engine's pre-existing halt-only metareasoning (KL-LUCB, KG stops), sized for a 64-visit cap, almost never halts on NN7 (0 of 4,527 and 9 of 4,437 decisions) and plays like a fixed cap | Empirically supported (dev) | section 8 |
| 13 | With a tactically literate evaluator (EXIT1) the strength gain disappears (0.490) and about 31% of the NN saving remains at non-inferior strength, while halving A1's budget loses (0.430) | Empirically supported (exploratory, one evaluator); the 30% bound is not met (ub95 0.701) | section 9 |
| 14 | Computation economy holds in CPU time (certificate cost << one NN evaluation) | Empirically supported | section 10 |
| 15 | GPU batching efficiency of the controller | Blocked (no usable GPU) | AUDIT.md section 4 |
| 16 | Foundry A01 non-inferiority | Refuted (as a claim of the 960-game study) | section 11 |
| 17 | Engine encodes every stone in all history planes at inference while training uses true history | Established by code reading | AUDIT.md item 8 |
| 18 | With EXIT1 (exploratory, all 315 2-ply openings), `C3LI@64` vs `A1@64`: 0.549 [0.522, 0.576] at 0.601 of A1's NN evaluations (ub95 0.612) | Empirically supported (exploratory, one evaluator) | section 9 |
| 19 | Pre-registered held-out test with EXIT1 (300 openings unseen by any design or training game): `C3LI@64` vs `A1@64` uses 0.484 of A1's NN evaluations (ub95 0.500) and 0.53 of its CPU per move at score 0.553 (lb95 0.527), while halving A1's budget loses (0.415, lb95 0.392) | Empirically supported (pre-registered confirmatory test passed; one evaluator, one game, CPU only); generality across evaluators and games Unresolved | section 9b; `PREREG_HELDOUT.json`; `evidence/heldout/VERDICT.json` |
| 20 | The historical theory anchors A3/A4 (`controller_sweep.py`) cost the same NN evaluations as A1 (1.007, 0.999) and are not distinguishable from it in strength at this sample on NN7 | Empirically supported (dev) | section 8 |

## 13. Success levels (task section 13)

**Level 1 (foundational blockers): achieved.**  A1 is rebuilt from the
historical constructors and runs through the real Python-Rust NN path with
physical receipts on the locked checkpoints; the serial path is
bit-reproducible (80/80 identical games across runs); one runner plays every
arm in one binary; the research computation actions are consumed by the
production search loops and the `search_nn` handler (no research-only
server), with censoring records.

**Level 2 (verifiable algorithmic improvement): achieved.**  Three families
were implemented natively and compared in the same runner against A1, plain
PUCT, fixed-budget A1, cheaper A1 budgets and the engine's pre-existing
halt-only metareasoning policies.  The exact lock is decision-preserving
(verified game by game) but saves about 1% in A1's parallel configuration;
the certificate-first computation selection improves strength by 460-530
Elo while cutting NN evaluations by 32-95% (development); internal
decided-leaf certificates (M1) are reported in section 7.  The cause of the
improvement is identified (exact 2-3-ply proofs replace search that the
evaluator cannot guide) and so is its weakness (its size depends on how
blind the evaluator is; per-checkpoint spread).

**Level 3 (original scientific aim): met for a scoped claim, on two
pre-registered confirmatory tests; generality is open.**

| Level-3 condition | NN7 bank, confirm split (`PREREG.json`, `C3L@64`) | EXIT1, held-out openings (`PREREG_HELDOUT.json`, `C3LI@64`) |
|---|---|---|
| at least 30% fewer NN evaluations, as in the original P2 | ratio 0.681, ub95 0.687: yes | ratio 0.484, ub95 0.500: yes |
| pre-defined non-inferiority | score 0.931, lb95 0.919 > 0.45: yes | score 0.553, lb95 0.527 > 0.45: yes |
| independent data | 209 openings disjoint from the 106 design openings, plan frozen first: yes (evaluators and engine shared) | 300 openings unseen by every recorded game incl. the evaluator's training games, plan frozen first: yes (evaluator shared with the exploratory study) |
| the benchmark can tell better allocation from less computation | no: halving A1's budget also passes (S2 0.479, lb95 0.455) | yes: halving A1's budget loses (H2 0.415, lb95 0.392) |
| sound computation economy with real overhead | CPU 0.68 of A1's per move; certificate cost a few percent of one NN evaluation: yes (CPU) | CPU 0.53 of A1's per move: yes (CPU) |
| clear mathematical and algorithmic counterpart | Lemma 1, Props. 2-3, probe-first order as satisficing search, consumed by the production loops: yes | as left, plus Prop. 4 (decided leaves become terminal nodes in `expand.rs`): yes |

Why the first test was not enough, and what the second adds.  The question
was whether intelligent control of MCTS computation gives better decisions
with less computation.  On the NN7 bank, NN search has almost no decision
value: `C3@1` (4.9% of A1's NN cost) wins 95% of the points, cutting A1's
own budget fourfold is non-inferior on the pooled bank (development data),
and halving it passes the same non-inferiority test on the confirm split
(S2: 0.479, lb95 0.455, at 0.539 of the cost).  That benchmark rewards
replacing NN search with exact computation and cannot show better
allocation.  With the EXIT1 evaluator, NN search has decision value (a
halved budget loses 60 Elo), and the controller that spends exact
computation where it settles the decision (root certificates, decided
leaves inside the tree) and stops when the decision cannot change (lock)
plays at least as well as A1 with about half of its NN evaluations, on
openings frozen before the games and never seen in design or training.

What the claim does not cover: other evaluators (EXIT1 is one network,
trained in this session on `C3L@64` self-play targets), other games or
board sizes, budgets other than the 64-visit cap, GPU inference cost
(Blocked), and wall-clock latency on an unshared host.  The saving comes
from exact computation actions chosen in place of NN evaluations; the
engine's pre-existing statistical stop rules save nothing measurable
against a fixed 64-visit cap on NN7 (KL-LUCB and KG at 0.955-0.956 of A1's
NN evaluations, the fixed cap at 0.957; A1's VOC halt with its adaptive
loop spends about 4% more than the fixed cap; section 8).  Status of the
intended claim: Empirically supported for one tactically literate evaluator
(pre-registered); generality across evaluators and games: Unresolved.

## 14. Limitations and next steps

* Evaluator.  The locked NN7 bank is near-uniform on tactics, so the
  primary result measures how much exact symbolic computation can replace
  uninformative NN search.  It does not show better allocation of NN
  computation; that question needs evaluators for which search has value.
  One expert-iteration round (EXIT1) gives a tactically literate prior on
  CPU, and the held-out test (section 9b) confirms the controller against
  A1 for that one evaluator.  The next step is several independently
  trained evaluators (further EXIT rounds, other seeds, a GPU-trained
  network), each with its own pre-registered held-out test, and an
  evaluator trained on A1's own search targets to remove the possibility
  that EXIT1's C3L-generated training data favours the certificate family
  (proposal N1 in `MATHHARNESS_P2.json`).
* Pooling.  The plan pooled three fixed checkpoints; per-checkpoint effects
  differ (checkpoint 41 fails the cost bound alone, and budget cuts help 41
  while hurting 101).  Future plans should pre-register per-evaluator
  criteria or model the evaluator as a random effect (N3).
* Independence.  Confirm openings are disjoint from development openings,
  but evaluators, engine and runner are shared; the colour-swapped pair of
  an opening is the unit, and all checkpoints of an opening are resampled
  together.
* Parallel nondeterminism.  The 4-thread A1 path is not bit-reproducible, so
  decision preservation of the lock is verified game by game only in the
  serial configuration; in the parallel configuration it is verified in
  distribution (L vs A1 scores 0.511 on NN7 and 0.500 with EXIT1).
* Measurement.  CPU times are paired within games but the host was shared
  with unrelated jobs; wall-clock latency is not used for claims; there is no
  GPU measurement.
* Not tested: the relaxed kappa-lock (wired, Conjectural); the history
  encoding fix for search requests (N5); deeper exact computation actions
  (N2); game-level reinvestment of saved computation (N6).
