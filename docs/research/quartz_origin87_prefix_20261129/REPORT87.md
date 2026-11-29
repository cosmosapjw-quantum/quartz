# Origin87 report

Frozen parent: 85c00eb47326ab21eb4c83d0bf103fc80b1c4d0e. R01-R10 and C01-C10 executed, auxiliary C07R/C07A/C07RF.

Actual completed evaluator calls: NN 341,605, Rapfi 329,185; total 670,790, distinct evaluator regimes; 2208 completed games. Excludes failed arena work (incomplete counts), synthetic protocol checks and historical reanalysis. No new A1 arena.

Historical data: 866 roots, 236 families, 61824 program labels, 335 compatible roots and 1931 unique action labels. Original MathHarness operators, 82 native parents plus6 offspring;105 arms. 16 new early grammar parents plus6 mutations from historical and OOF credit. Prior stage4 fitted coefficients transferred as prior, not fake early observations.

Theory: fixed-reference uniform-error/support gap bound and finite stopping recursion; corrected adaptive-reference bound includes EVSI, see THEORY_CORRECTION87.md. Exact 5191+15625 and exact counterexample, CAS scalar checks. Native prefix87 stops at 0/1/2/4 actual visits after one root NN, same tree/cache, safe action; old C0 parity.

Fresh 68 families (24/12/16/16); eligible TRAIN53 CAL24 TEST41 (effective families14/6/11); 472 actual stage views,12390 native program searches,1708 forced continuations. Stress selector minimum safe prior margin per phase; actual between-family mean not uniformly lower, no population extrapolation. Model freeze C07 before TEST. CAL KX5/VX2 prefix-only net .104167 and payoff .083333, none new beat both.

| arm | score | own NN/game | own NN/move | CPU ms/game |
|---|---:|---:|---:|---:|
| ADAPT | 0.854167 | 0.906250 | 0.293919 | 5.355300 |
| ANCHOR1 | 0.812500 | 2.812500 | 0.671642 | 13.075077 |
| ANCHOR2 | 0.833333 | 4.218750 | 1.009975 | 21.665362 |
| BAYES0 | 0.854167 | 0.906250 | 0.293919 | 4.995177 |
| BAYES1 | 0.854167 | 1.791667 | 0.589041 | 10.707908 |
| BAYES2 | 0.854167 | 2.750000 | 0.907216 | 14.583641 |
| BAYES4 | 0.895833 | 3.854167 | 1.350365 | 19.223170 |
| C0 | 0.854167 | 5.104167 | 1.449704 | 19.954831 |
| CHOSEN | 0.895833 | 3.854167 | 1.385768 | 17.082352 |
| CORE | 0.833333 | 2.447917 | 0.679191 | 13.206903 |
| ENTROPY | 0.906250 | 2.968750 | 1.067416 | 15.959837 |
| EVOLVED87 | 0.812500 | 1.406250 | 0.335821 | 7.171391 |
| GEOM | 0.895833 | 0.781250 | 0.287356 | 4.564536 |
| INFO | 0.833333 | 2.562500 | 0.773585 | 14.857542 |
| KX5 | 0.895833 | 3.854167 | 1.385768 | 16.520158 |
| LOCAL | 0.854167 | 0.927083 | 0.301695 | 5.374827 |
| M87_3 | 0.854167 | 9.385417 | 2.642229 | 35.693585 |
| PRIOR0 | 0.812500 | 1.406250 | 0.335821 | 7.074321 |
| RISK | 0.812500 | 1.406250 | 0.335821 | 8.016939 |
| SELECT83 | 0.906250 | 4.010417 | 1.394928 | 17.362674 |
| U8 | 0.833333 | 10.593750 | 2.793956 | 38.803763 |
| VX2 | 0.895833 | 3.750000 | 1.358491 | 15.204638 |

Actual 96 episodes per arm. KX5 chosen, identical to CHOSEN. GEOM E13 frozen before TEST (not selected by CAL): score 89.5833%, same as KX5, 75 vs370 own NN, 79.73% NN/game and79.26% NN/move reduction, paired score interval [-3.125,+3.125]pp, NN/game [77.92,81.18]%, NN/move [76.86,80.86]%, 2 paired outcome disagreements, 29 identical histories/score/cost. GEOM 73 stop0 and1 stop1. CPU point 4.565ms vs16.520ms. ENTROPY 90.625%, 285 own NN, interval score [0,3.125]pp; not selected. Multiple comparisons, descriptive intervals; fresh confirmation required.

Root TEST: KX5/VX2 .054878 net, payoff+.048780; GEOM .043415 net payoff0, BAYES0/ADAPT .04, ENTROPY -.131707. GEOM natural net -.0525 vs KX5 .01; stress +.134762 vs .097619. U8 continuation sensitivity GEOM -.049024 vs KX5+.068537. Do not promote from arena alone. Oracle at stage0 positive40/41, mean .044878 vs frozen KX5, same-or-higher payoff candidate41/41, reference in36/41. Scope actual measured support and fixed C0/B32 continuations, not optimal policy.

Rapfi separate: 38 TRAIN and16 CAL matched cap pairs,55 actual unique continuations (reuse when equal move); CAL selects Q80, same payoff and mean savings13.3125 calls. 96 actual games. Q80/ADAPT/SELECT equal 45.8333% score vs Q96 47.9167%, own NN/move46.7716 vs65.7154, NN/game631.417 vs1087.042, paired score CI[-6.25,0]pp, savings per move28.83% CI[18.04,36.57]%, per game41.91% CI[10.09,61.19]%. Q96 retained, Q80 candidate; Q64 unsupported and NOT_RUN.

Audit: both actual independent audit commands exit0, 2144 NN online decisions,2826 callback receipts, exact scalar replay, refit, canonical split/historical overlap0, 15 held-out actual searches48 NN and5 smoke parity searches16 NN. Rapfi 1918 proof receipts,3401 vote/wave receipts,37579 waves and physical cost/terminal audit. No native subagent or GPU; release121 warnings, no full Rust test suite or fresh original MathHarness archive selftest. First arena failed NumPy bool serialization; retained failed shards and raw error; only receipt conversion repaired, exact policy unchanged. Diagnostic first system Python lacked Torch, corrected venv. Actual feature extraction still Python; no full allocation profile.

See DRIFT87.md, NEXT87.md, DAG87.json, THEORY_CORRECTION87.md. No main merge or original P2 certification.
