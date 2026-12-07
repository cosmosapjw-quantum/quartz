# NEXT162 — contract for Origin162 (written at Origin161 C10)

Authority: this directory's `MATHHARNESS161.json` (weights), `EVIDENCE161.json` (machine-readable evidence,
including the gate levels of `DEPLOY161.json`), `PREDICTIONS161.json`, `CONVERGENCE161.json`, `LANES161.json`,
`FIGDATA161.json` (with the C09 diagnostics) and `FINAL_ATTESTATION161.json`. Origin160 and earlier canon stay as
lineage. P2 (Gomoku7 ≥ 30% full-NN evaluation reduction with the original pre-registered non-inferiority) remains
separate and unpromoted.

## 1. Fixed facts (do not re-derive)

1. **V2 bundle** (`QUARTZ161_V2=1` = package V + root minimum + robust deadline + allocator residency):
   fixed-N decisions identical to package V on 1,472 identity queries and on the 23 × 64 × 2 × 3 timing panel;
   query CPU 1/1.076 of package V at N = 128 [1.047, 1.106] (7.1% less), page faults 0; CPU-budget contract: 1 of
   8,832 queries above 1.5 × budget (the entry excess the root-minimum contract allows), none above 3 ×, none in the
   R02 domain (≥ 16 simulations of room).
2. **Robust deadline at fixed N** reads the clock ⌈log₂ N⌉ + 2 times (7 at N = 32, 9 at N = 128).
3. **Native prior convention**: when several legal moves share an action index (chess960: king move and castling),
   the prior is the distinct-action softmax with the action's mass split evenly between its moves; trainers must use
   slot logits l[a(m)] − ln n[a(m)].
4. **Student line, native decisions** (typed regret, test roots, six-family macro):
   * narrow L students are worse than L-w32 at N = 32 by 0.004–0.008 (widths 2–8) and equal at N = 128;
   * stake weighting (LW) and ensemble distillation on U (KS, KSW) change native regret by ≤ 0.003 (2 of 30 cells
     resolved, both at width 16, N = 32), although they lower the training-side raw-policy proxy by 0.007–0.017;
   * wider L students are better: width 64 −0.0031 (N = 32) and −0.0025 (N = 128), width 128 −0.0043 (N = 128),
     at κ₆₄ ≈ 1.01 and κ₁₂₈ = 1.05–1.09; the slope of L-w32 regret is 0.0089 per ln N.
5. **Selection**: Holm step-down on calibration roots disjoint from the stopping rows, with test validation,
   certifies a width below 32 in 14–16 lanes per arm; δ = 0.010 is wide relative to the measured gaps.
6. **Gate** (`DEPLOY161.json`): the V2 bundle is **D3** (build from the published head bit-identical to the C02
   executable, full native suite 846 passed / 0 failed / 89 ignored; identity, budget, timing, games, rollback).
   Games at equal CPU per move: V2 vs the Origin160 release 0.535 [0.504, 0.567]; certified students vs L-w32 0.476
   [0.448, 0.502] (margin 0.45 missed). Students: D2 in 7 lanes, D1 in 13 (no measurable CPU saving), D0 in 3.
   A narrow network saves at most 9.8% of a search's CPU (chess960).
7. **Decision rule** (C09 diagnosis, `DIAG161_C09.json`): the temperature-0 move is the last maximum of root visits
   over edges kept in descending prior order, so a tie goes to the lowest prior. On 736 opening positions (32 per
   lane, frozen L-w32): N = 32 — 298 tied, 297 decided to the lowest prior; N = 128 — 171 tied, 171 to the lowest
   prior. With zero simulations package V answers the least likely legal move (727/736); V2's root minimum runs one
   simulation and answers the prior's most likely move (30/32 go5_cn positions).
8. **Entry cost**: a move's budget includes a per-search model read (`per_search_exact_bytes`). With 8 and 16
   simultaneous copies of the go5_cn games (0.80 ms per move) the median entry is 1.3 × and 3.3 × the budget; neither
   engine searches, and V2 scored 0.156 and 0.096 against package V (the go5_cn network's top move is often the
   pass). Idle: 0.419; beside the C08 test build: 0.563; the C09 main run: 0.271.
9. **Frozen networks**: in go13_cn, go13_kr, go19_cn, go19_jp, go19_kr, gomoku15_caro and rapfi15 the prior is near
   uniform (largest prior 0.004–0.016) in the 16 positions of one parity of history length and near deterministic
   (≥ 0.996; gomoku15_caro 0.46–0.57) in the other 16; there N ≤ 128 visits N distinct edges once each.
10. **Convergence** (`CONVERGENCE161.json`): cost converged (gains 0.220 → 0.310 → 0.070, tail bound 0.021 < 0.05);
    budget converged; deployment converged at D3 (surprise recorded); selection converging; students narrowing (P6,
    P7 refuted); decision rule exploring. Predictions: 7 of 9 held.

## 2. Origin162 work, in this order

1. **Decision rule (bundle V3 candidate).** Break ties among the top visit count by the prior (then by move index),
   and answer a zero-visit root with the prior's most likely move. One switch, default off
   (`QUARTZ162_TIE=prior`). Identity with package V is broken by design, so the gate's identity criterion becomes:
   decisions equal to V2 wherever the top visit count is unique, equal to the prior-ordered rule wherever it is
   tied, and every other output byte-identical. Measurements: fixed-N typed regret on the C07 test roots with the
   same frozen networks and students (paired V3 − V2), and equal-CPU games V3 vs V2.
   Predictions to freeze at R10 before any run: (a) the six-family macro of V3 − V2 typed regret is < 0 at N = 32
   with an upper 95% bound < 0; (b) no family worsens by more than 0.002; (c) the tie-heavy lanes (go13, go19,
   rapfi15, gomoku15_caro, hex5, go5_cn, go9_jp) carry most of the gain; (d) games V3 vs V2 ≥ 0.5 with lower
   bound ≥ 0.45.
2. **Model read outside the move budget.** Load and verify the model once per process (keyed by its digest, re-read
   on change) or fix a budget floor at the measured entry p99 under the deployment's load. Re-run the go5_cn
   concurrency probe (1, 8, 16 copies) and record per-move entry cost in every game run.
3. **Re-measure the student and width line under V3** on the same test roots, without retraining: do P6, P7, the
   upward-width gain and the 0.476 student score survive a sane tie rule? Narrow students have flatter priors and
   may lose more to the current rule.
4. **Flat-prior side in seven lanes.** Check the side-to-move encoding and the training balance of the frozen
   networks in go13_cn, go13_kr, go19_*, gomoku15_caro and rapfi15; retrain on the GPU only if a defect is found.
5. **Stop** search-cost micro-optimization (tail bound 2% < 5%) and new student arms until 1–3 are done.

## 3. Do not

* re-derive the facts of section 1, or read Origin160–161 absolute regrets and strengths at N ≤ 128 without the
  tie-rule caveat (the Origin159 executable was not probed; assume the same until checked);
* compare V2 and V (or V3) in games at budgets below the entry cost under contention;
* promote P2, or treat the KS/KSW raw-policy proxy gains as native gains;
* delete backup objects without an explicit duplicate audit (`DEDUP161.json` deleted nothing).

## 4. Compute and handoff

Origin161 science compute: 14,371.0 native CPU-s and 3,868.6 GPU-s (+486.6 GPU-s superseded); backup and
verification are typed apart in `EVIDENCE161.json`. A first estimate for item 1 (to be fixed at R10): the C07
evaluation restricted to N ∈ {32, 128} for V2 and V3 on the existing students, about one third of C07's 9,178
CPU-s per arm, and V3-vs-V2 games at about C09's 2,873 CPU-s. Branch `research/quartz-origin161-distill-deploy-20261207`
(final head in `FINAL_ATTESTATION161.json`); portable package `Quartz_PhysMath_MathHarness_Origin161_20261208.zip`.
