# Origin96: finite-option native metacognitive controller
Parent: Origin95 0d2c8b930c9fca7b9a3cf9d3f32aee7ef58e7fe2. Research-only opt-in; no default change or promotion.

## Theory and implementation
R01-R10: joint utility/cost projection preserves the scalar linear mean and quadratic uncertainty form. Project beta=Mv, with v=(1,-16 lambda), before runtime. Finite rational projection 15625 cases; approximate argmax 3375 cases; 5600 fitted-model evaluations, max error 6.661e-16. Margin condition is sufficient when score error is bounded; 1e-10 native guard is an empirical fallback, not a proved global floating-point error bound. Rapfi hurdle splits change probability, conditional continuation benefit, and always-incurred root cost. Original THESIS P1 resource-rational controller and early-stop intent preserved. FEP/IIT-derived information features remain predictive hypotheses, not identified biological mechanisms; literal zero-tunability is not established. Original P2 A1/30%/NI gate not tested; P3 human cognitive signatures not tested; P4 runtime tested.

C01-C04: freeze 32 new NN families (3 checkpoints, paired roles), 16 Rapfi development and 16 separate arena families. Reuse 967 development roots and Origin95 cumulative weights. 30 new usable Rapfi paid pairs, 2 action changes, 32 continuations, 68549 calls. Combined 68 paid pairs, 4 changes; shrunk hurdle gain -0.02153. Actual weighted mutations from weak M1/O03 yielded MUT0=FISH+DIAG_LCB+ALL and MUT1=INTERACTION+NET_LCB+ALL. Their reused development CV means .908982 and .905698, not independent new credit.
C05: actual opt-in Rust options96 resident path, fixed-array feature and memory, cached model, projected mean/risk, reference fallback. Red test before change then green smoke, two new targeted tests. Initial mechanical patch aborted before writing due to ambiguous anchor; narrowed and reapplied. Release build succeeded with 122 warnings (not individually audited).
C06: 3868 native/reference pairs across 967 roots and 4 models, 0 mismatches. 4991 stage decisions, 4731 native; 260 GEOM-reference fallbacks; 0 option-tie fallbacks. 10502 evaluator calls.
C07: 1776 terminal games, 13247 moves, 340219 evaluator calls. Same evaluator on both sides for every game. 1632 NN games including 96 mirrors; 144 Rapfi games including 16 mirrors. Every trajectory and receipt audited. 192/192 M3 and 192/192 O02 matched native/reference trajectories, outcomes and calls; 32/32 HURDLE96 and Q64 likewise. 830/877 stage decisions native. No new policy promoted.
C08: 8000 paired-family bootstrap resamples; intervals marginal, not selection-adjusted confirmatory. Serial controlled timing 192 roots, 576 pairs, 1158 queries including six warmups, 906 calls. Paid CPU ratio native/ref M3 .7049, O02 .7634; paid wire ratio .3525/.4302. Host not reserved. Game sample and balanced timing sample differ.
C09: all 1294 distinct fresh mutant own-root contexts matched (649 MUT0, 645 MUT1), 962 calls, 441/461 stages native. Deterministic lineage and eight token credits reconstructed. Rust mcts_demo release regression: 680 passed, 0 failed, 89 ignored. No separate native subagent or full Python/other-bin suite.
C10: preserve stage receipt and raw evidence, latest weight snapshot; next work follows NEXT96. Metered runs: 421138 calls from development, differential, arena, timing and review, plus two smoke calls. Do not interpret repeated roots as independent observations.

## Fresh arena
NN (same three small NN checkpoints, 192 candidate games each):
| policy | score | calls/move | CPU ms/move | priced net vs B32 |
|---|---:|---:|---:|---:|
| B32 | .50000 | 16.95315 | 36.08357 | 0 |
| COMPACT_GEOM | .85417 | .26604 | .81221 | 1.24755 |
| SAFE_PRIOR0 | .83333 | .33243 | 1.06801 | 1.20042 |
| M3_REF | .85938 | .30616 | 1.47850 | 1.25651 |
| O02_REF | .86458 | .50183 | 2.00003 | 1.26146 |
| M3_NATIVE | .85938 | .30616 | .92814 | 1.25651 |
| O02_NATIVE | .86458 | .50183 | 1.44264 | 1.26146 |
| MUT0 | .85938 | .35901 | 1.03355 | 1.25318 |
| MUT1 | .86458 | .38450 | 1.10848 | 1.26281 |

M3 native vs reference CPU saving 37.224% [27.345,47.710]%; O02 27.869% [22.734,34.491]%. M3 vs GEOM priced net +.008958 [-.001979,.030104]; MUT1 +.015260 [-.005052,.044740]; neither establishes net superiority. M3 vs B32 call reduction 98.194% [98.003,98.354]%; this is not P2 certification. GEOM remains incumbent.

Rapfi (same pretrained NNUE, 32 candidate games each):
| policy | score | calls/move | CPU ms/move | priced net vs B128 |
|---|---:|---:|---:|---:|
| B128 | .50000 | 98.04438 | 19.21896 | 0 |
| Q64 | .43750 | 40.24331 | 10.92374 | .91244 |
| Q96 | .46875 | 57.24466 | 14.04779 | .50244 |
| OPTIONS95 | .43750 | 43.24455 | 12.49888 | .82994 |
| HURDLE96 | .43750 | 40.24331 | 11.78803 | .91244 |

HURDLE96 made 0/308 purchases; frozen policy equivalent to Q64 on arena but adds overhead. OPTIONS95 bought 34/314; net vs Q64 -.0825 [-.15675,-.034936] at same score. Q64 vs B128 score -.0625 [-.15625,0], so no noninferiority certification. Q64 remains incumbent.

## MathHarness and limitations
Every R/C stage has current cumulative bank snapshot. Two new evidence IDs: local Rapfi paired acquisition and fresh whole-game arena; no duplicate credit from native/reference twins, alias HURDLE96, timing repeats or reused CV. NN bank remains 16384 slots; 8 directly credited tokens, relative counts for untouched tokens shift through normalization. Local Rapfi proposal STOP64 .76038 / BUY96 .23962; whole-game proposal Q64 .49546 / OPTIONS95 .49546 / Q96 .00907. Tied masses are clipping artifacts, not equal measured performance or posterior model-truth probability. No numerical update on stages without independent utility evidence. Preserved historical lineage and source/seed hashes. Same-context verification, finite sample, game-family dependence, no human cognitive calibration. No cross-game transfer tested in this loop. No global proof of equivalence, deployment or policy promotion.
