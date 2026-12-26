# L04 Drift Audit (attempt-6)

- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).
- Primary eval aligned to Origin174 (`1:1` Gen0 `quartz_prod` + Gen1 `quartz_prod`, zero leakage vs `Gen0 U Gen1_train U Gen2_train`).
- Conditional decompositions saved separately for `g0_qtz_only`, `g1_qtz_only`, `g0_fixed_only`, and `g0_qtz_plus_fixed_1to1` with widening support ratios.
- Gen0 base MSE=`1.0788`, CE=`2.3675`.
- `mean`: Gen2 MSE=`0.7826` (True), CE=`2.3158` (True), Go=`0.6798` (vs `1.0641`), C4=`0.9467` (vs `1.2326`)
- `spread`: Gen2 MSE=`0.8237` (True), CE=`2.3325` (True), Go=`0.6844` (vs `1.0641`), C4=`0.9521` (vs `1.2326`)
- `matched_mean`: Gen2 MSE=`0.7726` (True), CE=`2.3393` (True), Go=`0.6025` (vs `1.0641`), C4=`0.9435` (vs `1.2326`)
- `non_degradation=True`, `interventions=True`, experimental weights NOT deployed.
