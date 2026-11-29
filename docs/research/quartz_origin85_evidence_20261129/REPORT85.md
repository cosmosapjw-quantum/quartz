# Origin85 report

Frozen parent: f025d9052f09b01a492a4f78c6b82348c4c2b212. R01-R10 and C01-C10 executed with C07R, C08A, C07RF auxiliary checkpoints.

Actual completed evaluator calls: NN 194,034, Rapfi 590,655, A1 56,177; total 840,866 across distinct evaluator regimes. 1536 actual games. Excludes synthetic protocol checks (no physical NN), failed compilation/import and historical reanalysis.

Historical bank: 727 roots, 197 families, 48501 native labels; 196 compatible roots, 1095 unique nonanchor action labels. 283 actual old target traces reconstructed, 112 new TRAIN traces. Full trace observation fit n=395, family weight 25. 70 native parents +6 descendants; 16 grammar parents +6 descendants. Fresh 73 eligible roots, 6789 native program evaluations, 297 actual explicit target searches, 1074 forced terminal continuations.

Theory: sufficient statistic J,z for target-local vector Gaussian observation; rank at most one update, nested Schur information identity. Exact rational 3332+2500 cases and Wolfram checks. 270 direct Gaussian numerical comparisons, duplicate/zero limits. Native trace85 allows 5/6/8 total visits, logs k=0/1/2/4 child-edge returns and counts without extra evaluation; fidelity chosen upfront. Old protocol preserved. Actual 12 replay searches/93 NN including frozen old target parity.

TRAIN/CAL: selected VX2 (FREE, CORE+GEOMETRY) at CAL net .115217 vs KX5 .110870. TEST: both .0916667 net, payoff +.0833333, future NN -.8333333. VEC and TRACE buy on 16/24 TEST roots; lower net .0829167/.0795833. TRACE Fisher J .048139/.092673/.132099; independent reverse diagnostic RMSE .614728/.614922/.615962 vs prefix .617402. Model information not verified decision gain.

| arm | score | own NN/game | own NN/move | CPU ms/game |
|---|---:|---:|---:|---:|
| C0 | 0.791667 | 4.652778 | 1.361789 | 15.729641 |
| CHOSEN | 0.791667 | 2.986111 | 1.155914 | 10.213579 |
| DIAG | 0.791667 | 3.930556 | 1.529730 | 13.679987 |
| EVOLVED85 | 0.791667 | 2.986111 | 1.155914 | 9.949177 |
| FEP | 0.791667 | 3.638889 | 1.416216 | 11.796461 |
| FORCE1 | 0.791667 | 3.750000 | 1.451613 | 12.257726 |
| FORCE2 | 0.791667 | 4.277778 | 1.655914 | 13.454659 |
| FORCE4 | 0.791667 | 5.500000 | 2.129032 | 16.814460 |
| JOINT | 0.791667 | 4.055556 | 1.561497 | 12.687723 |
| KX5 | 0.791667 | 2.986111 | 1.149733 | 10.217941 |
| M85_4 | 0.791667 | 8.319444 | 2.444898 | 24.465055 |
| MI | 0.791667 | 2.986111 | 1.149733 | 10.405200 |
| NEWFREE | 0.791667 | 2.986111 | 1.149733 | 10.312398 |
| Q | 0.791667 | 2.986111 | 1.149733 | 11.108651 |
| SELECT83 | 0.791667 | 3.194444 | 1.236559 | 12.488827 |
| TRACE | 0.791667 | 3.611111 | 1.405405 | 12.298113 |
| U8 | 0.763889 | 9.125000 | 2.659919 | 27.136104 |
| VEC | 0.791667 | 3.583333 | 1.387097 | 12.015002 |

All tested NN policies except U8 same paired score as KX5 in this panel; CHOSEN and KX5 same score/calls/game for aggregate, 66/72 identical history/score/calls; 0 paired outcome differences. CHOSEN uses slightly fewer moves so NN/move is slightly worse than KX5. No improvement over KX5; 35.82% NN/game saving vs C0, descriptive 95% family interval [21.74,46.05]%; 15.12% NN/move saving. TRACE buys 24x1+8x2, VEC 33x1, DIAG 1x1+31x2; no score gain. Keep KX5 and VX2 as controls.

Rapfi independent: 22 fresh forced pairs, 55 historical; separate post-action posterior and family OOF pre-purchase model. POST CAL selected but score 47.9167% vs Q96 50%, paired score interval [-6.25,0] pp; 29 purchases/5 post switches, own NN/move 65.828 vs 68.056. PREPOST and PRE84 decline all 39 opportunities each, identical to Q96. No promotion.

A1: 96 games, 4 fresh families/3 checkpoints/2 colors, common AZ96. A1 13/24, A1_GATE 23/24, C0 23/24, CHOSEN 24/24. A1_GATE 56 zero-NN bypasses/103 own moves, 235 charged screen calls; differing realized budgets. Original historical P2 still unresolved.

Independent NN audit: exact refit, scalar online decisions (865), program/action/cost/trajectory replay, no exact or canonical overlap across fresh root splits or compatible historical root sets; 12 actual parity reruns. Auxiliary proof/vote and pre/post gates, actual costs, A1 features/parity and games audited. Initial Python bridge indentation corrected before smoke, release build warnings (121). Native subagent/GPU not used, no full Rust suite or new MathHarness archive selftest. Previous FFI readout reused; full feature extraction port not implemented. No sequential adaptive stop yet.

See DRIFT85.md and NEXT85.md. No production merge.
