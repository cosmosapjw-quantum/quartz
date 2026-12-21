# L04 Drift Audit (attempt-2)

- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).
- Primary eval aligned to Origin174 (`1:1` Gen0 `quartz_prod` + Gen1 `quartz_prod`, zero leakage vs `Gen0 U Gen1_train U Gen2_train`).
- Conditional decompositions saved separately for `g0_qtz_only`, `g1_qtz_only`, `g0_fixed_only`, and `g0_qtz_plus_fixed_1to1` with widening support ratios.
- Gen0 base MSE=`0.9442`, CE=`2.3317`.
- `mean`: Gen2 MSE=`0.7632` (True), CE=`2.2402` (True), Go=`0.9493` (vs `1.1972`), C4=`0.9239` (vs `1.1213`)
- `spread`: Gen2 MSE=`0.8464` (True), CE=`2.2495` (True), Go=`0.9630` (vs `1.1972`), C4=`1.0593` (vs `1.1213`)
- `matched_mean`: Gen2 MSE=`0.8211` (True), CE=`2.2404` (True), Go=`0.8901` (vs `1.1972`), C4=`0.9681` (vs `1.1213`)
- `non_degradation=True`, `interventions=True`, experimental weights NOT deployed.
