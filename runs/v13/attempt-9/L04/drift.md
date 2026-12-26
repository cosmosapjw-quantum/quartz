# L04 Drift Audit (attempt-9)

- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).
- Primary eval aligned to Origin174 (`1:1` Gen0 `quartz_prod` + Gen1 `quartz_prod`, zero leakage vs `Gen0 U Gen1_train U Gen2_train`).
- Conditional decompositions saved separately for `g0_qtz_only`, `g1_qtz_only`, `g0_fixed_only`, and `g0_qtz_plus_fixed_1to1` with widening support ratios.
- Gen0 base MSE=`1.2350`, CE=`2.3992`.
- `mean`: Gen2 MSE=`0.7151` (True), CE=`2.3259` (True), Go=`1.0115` (vs `1.0541`), C4=`0.7891` (vs `1.4210`)
- `spread`: Gen2 MSE=`0.7888` (True), CE=`2.3287` (True), Go=`1.3216` (vs `1.0541`), C4=`0.8351` (vs `1.4210`)
- `matched_mean`: Gen2 MSE=`0.7561` (True), CE=`2.3275` (True), Go=`1.2202` (vs `1.0541`), C4=`0.8060` (vs `1.4210`)
- `non_degradation=True`, `interventions=True`, experimental weights NOT deployed.
