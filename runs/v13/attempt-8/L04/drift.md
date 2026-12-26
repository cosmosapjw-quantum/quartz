# L04 Drift Audit (attempt-8)

- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).
- Primary eval aligned to Origin174 (`1:1` Gen0 `quartz_prod` + Gen1 `quartz_prod`, zero leakage vs `Gen0 U Gen1_train U Gen2_train`).
- Conditional decompositions saved separately for `g0_qtz_only`, `g1_qtz_only`, `g0_fixed_only`, and `g0_qtz_plus_fixed_1to1` with widening support ratios.
- Gen0 base MSE=`1.0275`, CE=`2.3760`.
- `mean`: Gen2 MSE=`0.7243` (True), CE=`2.2826` (True), Go=`0.7396` (vs `1.2886`), C4=`0.9597` (vs `1.4978`)
- `spread`: Gen2 MSE=`0.7007` (True), CE=`2.2804` (True), Go=`0.6499` (vs `1.2886`), C4=`0.9346` (vs `1.4978`)
- `matched_mean`: Gen2 MSE=`0.6888` (True), CE=`2.2783` (True), Go=`0.7318` (vs `1.2886`), C4=`0.9690` (vs `1.4978`)
- `non_degradation=True`, `interventions=True`, experimental weights NOT deployed.
