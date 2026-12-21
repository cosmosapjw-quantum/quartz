# L04 Drift Audit

- Teacher-free (`I9=0`) all-7-family Gen0->Gen1->Gen2 co-evolution on frozen RC (`9` CUDA fits, 3 heads x 3 seeds).
- Gen0 base MSE=`1.0848`, CE=`2.4085`.
- `mean`: Gen2 MSE=`0.8003` (True), CE=`2.3920` (True), Go=`0.9662` (vs `1.0901`), C4=`0.9149` (vs `1.0530`)
- `spread`: Gen2 MSE=`0.8343` (True), CE=`2.3887` (True), Go=`1.0014` (vs `1.0901`), C4=`1.0589` (vs `1.0530`)
- `matched_mean`: Gen2 MSE=`0.7865` (True), CE=`2.4099` (False), Go=`1.0402` (vs `1.0901`), C4=`0.9721` (vs `1.0530`)
- `non_degradation=False`, `interventions=True`, experimental weights NOT deployed.
