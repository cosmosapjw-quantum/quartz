# Origin86 report

Frozen parent: f908907fd955492c763f2332a34ac7dae49cfdaa. R01-R10 and C01-C10 executed; C07R/C07RF auxiliary checkpoints.

Actual completed evaluator calls: NN 198,770, Rapfi 318,685; total 517,455 across distinct evaluator regimes. 1608 actual games. Excludes synthetic protocol checks, historical reanalysis and failed publication. No A1 arena this turn.

Historical bank: 800 roots, 218 families, 55290 native labels; 269 compatible roots, 1559 unique nonanchor action labels. 76 native parents +6 descendants, 14 grammar parents +6 descendants. Fresh 66 eligible roots, 6534 native program evaluations, 242 actual paired probes and 242 single-target probes, 876 terminal continuations. Actual effective families TRAIN6/CAL4/TEST8.

Theory: contrast direction l, common-mode cancellation, Gaussian rank-one update, exact two-arm KG, finite Bellman recursion with sunk costs cancelled only at intermediate stop. Exact rational 5625+15625, Wolfram checks, 270 Gaussian and45 quadrature checks. Native opt-in pair86 schedule f,b,b with STOP/CONTINUE after1 and2, same resident tree and exact receipts; new cap actual5/6/7, original requested cap7 preserved. Old API parity.

TRAIN/CAL: actual 69/63 paired observations. Nested family OOF stage contrast and continuation gain, purchase from realized full downstream cost. KX5 retained: no grammar beat both KX5 and VX2 on CAL. TEST 110 pair observations/29 roots: no positive payoff or priced utility alternative relative to frozen KX5 prefix-only readout (101 zero payoff,9 negative). Paid oracle zero, scoped to measured action support and C0/B32 continuations. No universal impossibility. Stage1 Gaussian contrast RMSE .612378 vs prior .650217, stage2 .613601, stage3 .650776; direct model not improved. Residual diagnostic separately fit by split, stage2 .36788 stage3 .30948 TEST correlation; not calibrated Gaussian noise law.

| arm | score | own NN/game | own NN/move | CPU ms/game |
|---|---:|---:|---:|---:|
| ADAPT | 0.902778 | 4.819444 | 1.676329 | 20.397533 |
| C0 | 0.847222 | 6.527778 | 1.660777 | 23.618227 |
| CHOSEN | 0.902778 | 4.097222 | 1.453202 | 16.294126 |
| DIAG | 0.902778 | 5.972222 | 2.037915 | 22.629773 |
| EVOLVED86 | 0.902778 | 4.097222 | 1.453202 | 15.638411 |
| FEP | 0.902778 | 5.972222 | 2.037915 | 25.436605 |
| FORCEADAPT | 0.902778 | 5.305556 | 1.827751 | 22.969380 |
| FREE86 | 0.902778 | 4.097222 | 1.453202 | 15.804782 |
| KX5 | 0.902778 | 4.097222 | 1.453202 | 18.182445 |
| M86_1 | 0.847222 | 12.472222 | 2.815047 | 40.004357 |
| MI | 0.902778 | 4.097222 | 1.453202 | 15.785199 |
| PAIRKG | 0.902778 | 5.972222 | 2.037915 | 23.126772 |
| REFIT | 0.902778 | 4.097222 | 1.432039 | 16.504525 |
| SELECT83 | 0.888889 | 4.097222 | 1.460396 | 16.210913 |
| STOP1 | 0.902778 | 4.916667 | 1.743842 | 19.434532 |
| STOP2 | 0.902778 | 5.736111 | 2.034483 | 22.106570 |
| STOP3 | 0.902778 | 6.555556 | 2.325123 | 26.112465 |
| TRACE85 | 0.902778 | 4.888889 | 1.725490 | 18.476939 |
| U8 | 0.805556 | 13.125000 | 3.118812 | 47.185674 |
| VX2 | 0.902778 | 4.097222 | 1.453202 | 15.214091 |

KX5/CHOSEN identical in all72 paired episodes, score65/72 vs C0 61/72, 295 vs470 own NN. VX2 identical score/calls and68/72 full histories+cost. KX5/CHOSEN vs C0 +5.56pp and37.23% NN/game saving; paired score interval [1.39,9.72]pp, NN/game saving interval [28.89,44.19]%. ADAPT buys31 times (28 stop1,3 stop3),37 extra NN,3 switches,347 own calls vs295 KX5. FORCEADAPT 62 purchases,57 stop1,5 stop3,72 extra calls. STOP3 177 extra,472 total. Conditional stopping saves vs fixed stop3 at same score but not free. PAIRKG/DIAG/FEP equal scores/costs with120 extra calls; MI abstains. REFIT same score and own NN/game, slightly lower NN/move; no independent promotion. Bootstrap family intervals descriptive, fixed checkpoints. Timing aliases not independent.

Rapfi separate: 16 new TRAIN and5 CAL pairs,77 historical; category Dirichlet and shrunk signed conditional future cost, pre OOF actual cost. Q96 selected before arena; all7 policies score13/24. PRENEW 1/9 purchase no switch, POSTNEW9 purchases no switch; Q96 retained. POST85 four post switches, slight per-game point saving but worse per-move, not promoted.

Independent NN scalar replay and refit,1323 actual online decision records, all chronological costs and legal outcomes, no exact or canonical board overlap across fresh splits or prior compatible states. 12 actual evaluator replays90 calls (9 paired stop1/2/3 +3 prior target parity). Rapfi proof/wave/target/purchase/refit audit. Both audit commands exit0. A1 exact historical manifest absent in bounded search, prior attribution preserved, no new A1 games or P2 certification. No GPU/native subagents/full Rust suite/new MathHarness archive selftest. Rust release build121 warnings; Python model and feature extraction remain research path. Publication whitespace gates C05 and C09 repaired; raw A1 search preserved gzip.

See DRIFT86.md, NEXT86.md, DAG86.json; no main merge.
