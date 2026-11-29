# Origin84 report

Frozen parent: 5fbec231856c50c42b084545a57e992e0fcf5621. Full R01-R10 and C01-C10; two additional stage checkpoints C07R and C08A.

Actual completed evaluator calls: NN panel 187,263 (root/arena/smoke/old-new parity); Rapfi 340,165; A1 25,274 (includes 1180 generic preflight and 1180 reference calls). Distinct evaluator regimes, not a common performance unit. Completed arena/diagnostic games 1080. Failed build/import attempts not included.

Historical bank: 651 roots, 179 families, 41889 program labels; 120 compatible roots, 665 unique nonanchor labels. Six native and six grammar descendants. 76 fresh eligible roots, 6612 program evaluations, 283 actual targeted probes, 1012 terminal continuations; 936 NN arena games.

Observation fit: beta 0.008015202298026106, residual variance 0.011510568326042183, effective family weight 6.999999999999999, TEST RMSE 0.1191799261753862, max unscaled CORR KG 0.010742568861902382; price for 4 calls .04. KX5 CAL-selected, no paid actions in arena or TEST. TEST net 0.15156250000000002 equals SELECT83, both payoff delta 0.125. FORCE TEST net 0.1146875; no arena score gain.

| arm | score | own NN/game | own NN/move | CPU ms/game |
|---|---:|---:|---:|---:|
| C0 | 0.902778 | 5.208333 | 1.595745 | 20.130400 |
| CHOSEN | 0.916667 | 3.541667 | 1.321244 | 15.654601 |
| CORR | 0.916667 | 3.541667 | 1.321244 | 13.996178 |
| DIAG | 0.916667 | 3.541667 | 1.321244 | 15.601889 |
| E0083 | 0.902778 | 4.236111 | 1.473430 | 17.538998 |
| EVOLVED84 | 0.916667 | 3.541667 | 1.321244 | 14.132938 |
| FORCE | 0.916667 | 6.500000 | 2.387755 | 24.079631 |
| M84_3 | 0.902778 | 10.388889 | 2.956522 | 37.369921 |
| MI | 0.916667 | 3.541667 | 1.321244 | 14.366559 |
| NATIVE83 | 0.916667 | 3.750000 | 1.363636 | 15.077066 |
| NEWFREE | 0.916667 | 3.541667 | 1.321244 | 14.341600 |
| SELECT83 | 0.916667 | 3.750000 | 1.363636 | 15.458154 |
| U8 | 0.875000 | 13.875000 | 3.233010 | 51.692909 |

NN paired bootstrap, 4000 family resamples: see AUDIT84.json. All six CHOSEN/CORR/DIAG/MI/NEWFREE/EVOLVED84 trajectories and costs identical within each matched episode, not independent evidence. NATIVE83 exactly matches SELECT83. KX5 and SELECT83 same score per matched episode; 47/72 trajectory/cost identical. New KX5 NN/game improves point estimate 5.56%, CPU/game does not.

Rapfi: real same-root opt-in pre-purchase callback (no replay on live decline); 17 forced action pair controls verify decline vs Q96. Fit replay passes. PRE declines all 27 arena opportunities; all 24 episodes identical to Q96. TARGET 19 purchases, lower point NN/game but lower score. Retain Q96.

A1 attribution diagnostic: 48 games, 2 families, three checkpoints, both colors, common AZ96 opponent. A1 5/12, A1_GATE 11/12, C0 and CHOSEN 12/12. A1_GATE charges all C0 screen calls including uncertain roots; not a pure no-cost proof intervention or matched effective budget. Original P2 unresolved.

Verification: rational theory checks, Wolfram scalar checks, KG quadrature, two Rust readout unit tests red/green, actual target protocol reject/accept, release builds (warnings remain), 960 root views and 83 live readout decisions parity, 5691 score entries, independent locked refit and semantic audit for NN and Rapfi, A1 ledger/parity. No full Rust suite, no fresh MathHarness archive selftest, no GPU or native subagents. Initial Rust Rapfi borrow failure fixed; A1 system-Python torch import failed then rerun with existing venv; raw failure preserved. Publication log whitespace gate repaired without altering raw failure archive.

See DRIFT84.md, NEXT84.md, DAG84.json and stage receipts. No production merge or original P2 claim.
