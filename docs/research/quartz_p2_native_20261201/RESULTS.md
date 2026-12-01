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

## 1. Benchmark integrity

| Check | Result | Status |
|---|---|---|
| A1 path | `quartz` NNSearchClient -> Rust `search_nn`, original `controller_sweep` constructors; physical forward rows recorded by a torch pre-hook equal `evaluator_calls` in every move record | Implementation-verified |
| Determinism of the serial path | `A1_t1@64` vs `A1_t1@64`, model 101, 40 dev openings x 2 colours, run twice: 80/80 games identical move by move, identical evaluator calls (31,689 per side) | Empirically supported |
| Censoring | server restarts after the pre-existing 120 s search stall are recorded per move (`server_restart`); counts are listed per comparison below; no game was dropped, no illegal move occurred | Implementation-verified |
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
