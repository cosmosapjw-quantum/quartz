# L04 Drift Audit (attempt-3)

- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).
- Primary eval aligned to Origin174 (`1:1` Gen0 `quartz_prod` + Gen1 `quartz_prod`, zero leakage vs `Gen0 U Gen1_train U Gen2_train`).
- Conditional decompositions saved separately for `g0_qtz_only`, `g1_qtz_only`, `g0_fixed_only`, and `g0_qtz_plus_fixed_1to1` with widening support ratios.
- Gen0 base MSE=`1.0104`, CE=`2.3534`.
- `mean`: Gen2 MSE=`0.8081` (True), CE=`2.2560` (True), Go=`0.8876` (vs `1.4017`), C4=`1.0136` (vs `1.2024`)
- `spread`: Gen2 MSE=`0.8226` (True), CE=`2.2510` (True), Go=`0.8547` (vs `1.4017`), C4=`1.2630` (vs `1.2024`)
- `matched_mean`: Gen2 MSE=`0.7680` (True), CE=`2.2618` (True), Go=`0.8192` (vs `1.4017`), C4=`0.9977` (vs `1.2024`)
- `non_degradation=True`, `interventions=True`, experimental weights NOT deployed.
