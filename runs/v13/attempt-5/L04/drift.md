# L04 Drift Audit (attempt-5)

- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).
- Primary eval aligned to Origin174 (`1:1` Gen0 `quartz_prod` + Gen1 `quartz_prod`, zero leakage vs `Gen0 U Gen1_train U Gen2_train`).
- Conditional decompositions saved separately for `g0_qtz_only`, `g1_qtz_only`, `g0_fixed_only`, and `g0_qtz_plus_fixed_1to1` with widening support ratios.
- Gen0 base MSE=`1.0231`, CE=`2.3785`.
- `mean`: Gen2 MSE=`0.7084` (True), CE=`2.2774` (True), Go=`0.7149` (vs `0.9816`), C4=`0.8755` (vs `1.2152`)
- `spread`: Gen2 MSE=`0.7239` (True), CE=`2.3136` (True), Go=`0.7814` (vs `0.9816`), C4=`0.8741` (vs `1.2152`)
- `matched_mean`: Gen2 MSE=`0.6977` (True), CE=`2.3045` (True), Go=`0.6840` (vs `0.9816`), C4=`0.9071` (vs `1.2152`)
- `non_degradation=True`, `interventions=True`, experimental weights NOT deployed.
