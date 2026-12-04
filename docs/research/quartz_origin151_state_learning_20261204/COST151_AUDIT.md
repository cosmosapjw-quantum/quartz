# Cost151: whole-pipeline metacontroller results

**552 calibration queries,828 heldout queries and46 actual games completed once. No query/runtime/protocol failure occurred.** The frozen route selected baseline in all23 lane/model settings. All46 games are policy aliases and supply no playing-strength advantage evidence.

## Verified contracts

- Archived native replay:92/92 byte-identical x256 inputs and matching legal lists, max absolute difference0.
- Prospective roots:92 fixed-seed histories, all accepted on their first attempt; no exact feature/transcript overlap with the declared Origin150 archives.
- Heldout route/base parity:276/276 matching chosen actions, full policies, iterations and evaluator-call counts.
- Actual games:34 native terminals and12 ply-censored, with23/23 color-swapped pairs sharing identical typed transcripts; terminal alias WDL17–0–17.
- Physical NN evaluations:70,023; preparation used0. Three timing repeats are not three independent states.

## Costs

- Sum of instrumented complete pipelines: 128.155994 CPU seconds.
- Measured run() block: native child 121.769749 CPU seconds + wrapper 10.872338 = 132.642087 CPU seconds; elapsed wall 131.678624 seconds.
- Native startup/shutdown and unallocated protocol CPU beyond per-pipeline intervals: 2.737 ms. Wrapper work outside those intervals: 4.483356 s.
- Actual heldout route selection median 2379.5 ns, maximum 7254 ns; this is measured overhead, not a statistical cost bound.
- Handler/search/model clocks are subsets of native process CPU and are never added again. CLI archive/source verification before run() and final summary serialization after it are outside RUN_TOTALS; their Python CPU was not separately instrumented. Preparation has a separate lifetime ledger.

## Heldout median complete CPU ratios

| Lane | Full transfer / B | Frozen route / B | Full-transfer action agreement |
|---|---:|---:|---:|
| chess | 2.9455 | 1.0007 | 12/12 |
| chess960 | 3.2279 | 1.0388 | 12/12 |
| go13_cn | 72.0834 | 0.9840 | 12/12 |
| go13_jp | 59.1439 | 1.0084 | 12/12 |
| go13_kr | 75.3012 | 1.0241 | 12/12 |
| go19_cn | 135.4164 | 1.0281 | 12/12 |
| go19_jp | 148.0535 | 1.0090 | 12/12 |
| go19_kr | 142.3035 | 0.9994 | 12/12 |
| go5_cn | 4.8307 | 1.0222 | 12/12 |
| go9_cn | 34.7583 | 1.0074 | 12/12 |
| go9_jp | 32.3505 | 0.9945 | 12/12 |
| go9_kr | 23.7453 | 0.9945 | 12/12 |
| gomoku15_caro | 6.3154 | 1.0800 | 12/12 |
| gomoku15_free | 5.1641 | 0.9719 | 12/12 |
| gomoku15_omok | 10.0775 | 0.9875 | 12/12 |
| gomoku15_renju | 12.8170 | 0.9595 | 12/12 |
| gomoku15_std | 7.6090 | 0.9980 | 12/12 |
| gomoku7 | 1.5995 | 0.9778 | 9/12 |
| gomoku9 | 1.9751 | 0.9848 | 12/12 |
| gravity_connect4 | 0.7308 | 1.0024 | 6/12 |
| hex5 | 1.5221 | 1.0668 | 12/12 |
| rapfi15 | 6.1515 | 1.0090 | 12/12 |
| tictactoe | 0.6932 | 1.0015 | 12/12 |

The full transfer is cheaper in median only for TTT and C4 in this panel. Calibration nevertheless had at least one CPU-increasing root in each lane, and the fixed rule chose baseline. Criteria were not relaxed after seeing heldout outcomes. Full-transfer decisions differ on some heldout roots, so cost differences alone do not prove equal-quality superiority.

## Scope and development implication

Keep the baseline bypass for these frozen small MLPs. A later study may test a cheaper state-conditional certificate scheduler, particularly for TTT/C4 opportunities; this run does not authorize transferring its route to new weights or changing the locked criterion. Large Go full-root scans are expensive even when NN call counts are reduced. The historical NN7 A1/C3LI result remains a different evaluator/configuration claim.

Native Go verdicts are exact only under the current native scoring implementation. GO_ADJUDICATION151 preserves the earlier GNU/native disagreements; this cost study performs no new external adjudication.

All numerical results above are descriptive finite-panel observations. No population confidence interval, conditional safety bound, stronger-play claim, or shared-host speed benchmark is asserted. Raw receipts and source/plan/model identities are retained in COST151_AUDIT.json.
