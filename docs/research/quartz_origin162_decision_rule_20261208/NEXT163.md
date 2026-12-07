# NEXT163 — contract for Origin163 (written at Origin162 C10)

Authority: this directory's `MATHHARNESS162.json` (weights), `EVIDENCE162.json` (machine-readable evidence, including
the gate levels of `DEPLOY162.json`), `PREDICTIONS162.json`, `CONVERGENCE162.json`, `LANES162.json`,
`FIGDATA162.json` and `FINAL_ATTESTATION162.json`. Origin161 and earlier canon stay as lineage. P2 (Gomoku7 ≥ 30%
full-NN evaluation reduction with the original pre-registered non-inferiority) remains separate and unpromoted.

## 1. Fixed facts (do not re-derive)

1. **Final-move rules** (C06 with the C07 correction; 23 lanes × 256 test roots, frozen hidden-32 networks, all rules
   read from one search per root). V2's macro typed regret is 0.0949 (N = 32) and 0.0661 (N = 128). The hybrid rule
   (top-count ties at n* ≥ 2 by mean value, then prior, then move id; at n* ≤ 1 by prior; the engine's override kept)
   lowers it by 0.0162 [0.0128, 0.0197] and 0.0089 [0.0082, 0.0097], with no family worse than +0.0002. The prior
   rule (NEXT162's) lowers it by 0.0086 and 0.0065 but loses in hex, tictactoe and connect4, where ties are between
   visited edges. gomoku15_free carries 54% of the summed gain (regret 0.484 → 0.182 at N = 32).
2. **Report field.** `memory.origin162.decision.last` is the visit rule's last maximum; the engine's move is `native`.
   They differ on overridden queries (forced win, reinvestment): 8,390 of 1,165,824 decisions in the C07 panel, 100
   of 5,888 frozen-network test queries. The V2 baseline is the engine's move.
3. **Lazy buckets** (`QUARTZ162_LAZY_TT=1`): value-identical (I1 on 1,472 queries, replay on 368, E4 on 1,165,824
   decisions). Complete query CPU V2 / lazy: 1.448 [1.411, 1.487] at N = 32, 1.156 [1.113, 1.200] at N = 128 (macro);
   small boards gain most (tictactoe 3.3×, connect4 1.9× at N = 32); 13–19-line boards spend 5–16% more at N = 128
   (go19 0.88–0.93, gomoku15 0.86–0.92, rapfi15 0.89). The entry is 4.3× (N = 32) and 3.9× (N = 128) shorter. A bucket
   materialized inside the search costs less than one filled at the entry (go5_cn touches 234.5 of 256 buckets and
   still gains 1.41×); the reason is not attributed.
4. **Entry under contention** (go5_cn, 1 ns budget): lazy / V2 entry median 0.228, 0.077, 0.020 with 1, 8, 16
   processes; V2's entry is 0.15, 0.55 and 2.57 go5_cn move budgets, the lazy entry 0.04–0.05. The Origin161 claim that
   the move budget contained a per-search model read was wrong: the entry is the table fill (R01).
5. **Budget contract** (Origin160 C08 budgets, 8,832 queries per arm): V3 0 queries above 1.5 × budget, V2 11; none
   above 3 ×. V3 completes fewer simulations per budget on large boards (V3/V2 iterations 0.89–0.96 in gomoku, go,
   chess).
6. **Students** (re-measured under the rules): narrow-gap (L widths 2–8 − L-w32, N = 32) 0.0058 under V2, 0.0053
   under V3h (paired change −0.0005 [−0.0010, −0.0001]); the arms LW, KS, KSW stay within ±0.002 with no resolved
   pooled cell; widths 64 and 128 gain 0.003–0.004. Certification under V3h: 21 lanes deployed below 32 (15 at
   KSW-w2); the certified set depends on the bootstrap replicate set in 1 of 23 lanes.
7. **Flat priors**: the frozen value head splits the seven lanes by side (C03); gomoku15_free fans out on both sides
   (90% one-visit ties at N = 32); in go9_jp and go13_kr the most likely move on fan-out roots is nearly a fixed move,
   and every rule that trusts the prior loses there (+0.022 and +0.005 at N = 32). No retraining ran (P9 refuted).
8. **Gate** (`DEPLOY162.json`): lazy buckets **D3** (lane by lane slower at N = 128 in 16 of 23 lanes;
   the frozen macro is carried by the single-lane families tictactoe, connect4 and hex); hybrid rule alone **D1** (G6:
   0.494 under the protocol load); prior rule **D1** (G3); V3 bundle **D3** (G6: 0.582); students **D1** in 21 lanes
   (pooled game lower bound 0.449 < 0.45) and **D0** in 2. G1: the clean build from the published head reproduces the
   C02 executable (`f4b04a4a…`) after the test-only line fix `df1e0aec`; 856 passed, 0 failed, 89 ignored. At N = 128 a
   certified student saves at most 10.7% of a search's CPU.
9. **Games** (equal CPU per move): V3 vs V2 0.582 [0.554, 0.611] under the protocol (8 workers beside a
   build); 0.507 [0.479, 0.535] with the eight lanes where V2's median entry is at least half the move budget replayed at
   low load (V2's entry 0.52–1.05 budgets under load, 0.27–0.46 at low load). Hybrid rule alone 0.494 [0.465, 0.521]
   under load, 0.525 [0.499, 0.551] in the low-load composite. go13_cn and go13_kr collapse under the rule (0.05–0.17):
   the disfavoured side's prior favourite is the pass (34% of the rule side's moves in go13_kr). Students vs L-w32 under
   V3 0.473 [0.449, 0.498].
10. **Convergence** (`CONVERGENCE162.json`): **more focused work needed**. Exploring: entry, deployment, decision
    rule, selection, flat prior; converged: search cost, budget contract; converging: students. Predictions: 9 held,
    5 refuted (P2b, P2c, P3b, P7, P9), 2 untested; surprise rate 0.36.

## 2. Origin163 work, in this order

1. **Network repair for the fan-out lanes (GPU).** Side-balanced value targets (colour-flip augmentation and a
   per-side mean constraint on the value head), policy targets regenerated with the repaired evaluator, for the seven
   C03 lanes plus gomoku15_free; check the position dependence of the prior in go9_jp and go13_kr first (a fixed
   favourite move across positions is a training-data or encoding defect). Freeze before training: fan-out share at
   N = 32 falls below 0.25 in each repaired lane, and macro V3h regret on the same 256 test roots falls by at least
   0.005 with no family worse; in go13_cn and go13_kr the rule side's pass share in games falls to the engine
   side's level.
2. **Gate revision before any new default.** Games at low load (one or two workers, nothing else running) with
   the entry recorded per move, and a lane-level bound (no lane below 0.40 with an upper bound below 0.50); G5 with a
   per-lane bound (no lane slower than 0.95 at N = 32 or 128) beside the macro. Re-play V3 vs V2 and the rule alone
   under the revised protocol.
3. **Lazy buckets on large boards.** Profile both arms per family (perf with DWARF call graphs) to attribute the
   per-bucket cost difference; then a lazy variant that keeps the slot prefetch for materialized buckets, table reuse
   across searches (clear instead of reallocate), or a per-lane size rule. Gate: 13–19-line boards no slower than V2
   at N = 128 with the small-board gain kept.
4. **Final-move rule after the repair.** Re-measure q versus prior at n* ≤ 1 by family on the repaired networks only;
   no lane-specific rule.
5. **Selection.** Re-run the Holm step-down with 20,000 replicates and report the certified set's stability over
   replicate seeds; keep δ = 0.010 unless a new frozen rule replaces it.
6. **Stop**: new student arms (no resolved gain in two rounds) and value-identical micro-optimization other than
   item 3. The compact-network goal moves to where the CPU goes: at N = 128, replacing the width-32 network by the
   certified student saves at most 10.7% of a search's CPU, so narrower networks cannot buy much until the search's
   own cost falls.

## 3. Do not

* read the report's `last` field as the engine's move;
* compare V2 and V3 in games where the baseline's median entry exceeds half the move budget without the low-load
  replicate beside it;
* promote P2, or the KS/KSW training-side proxy gains, or the go9_jp / go13_kr losses into a rule change;
* delete backup objects without an explicit duplicate audit.

## 4. Compute and handoff

Origin162 science compute: 15,325 native CPU-s (frontier 9,368; games 4,490 plus the low-load replicate 280;
timing 426; regime 278; identity 136; entry probes and the R02 pilot 347), the C03 GPU diagnosis 60 GPU-s with 3,981
host CPU-s, and 38 CPU-s of superseded R02 pilot runs; engineering (three release builds, two test suites) and
publication, backup and verification are typed apart in `EVIDENCE162.json`. A first estimate for item 1 (to be fixed at
R10): regenerating the targets of eight lanes with the repaired evaluator at the Origin161 C03 extraction rate, and
GPU training of width-32 networks at the Origin161 C04 rate (3,868.6 GPU-s for 1,518 students). Branch
`research/quartz-origin162-decision-rule-20261208` (final head in `FINAL_ATTESTATION162.json`); portable package
`Quartz_PhysMath_MathHarness_Origin162_20261208.zip`.
