# C08 Drift Audit (attempt-2, k=2)

- Calibrated `shared_load.py` (`k_burst=5`).
- Isolated worker cores `[0, 1, 12, 13]` vs arena server cores `[2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20]` (disjoint from shared load `9` and `10,11`).
- Piloted 4 P8 strata x 16 dev rounds each (64 rounds = 1,152 dev games) on repaired QZ173 vs v1.2.0.
- 10,000-run MC joint power at `k=2` (`1/alpha_2=120`, `min_B_tail=720`) recommends `B_per_stratum=800` (`est_g01_hours=4.80h`).
- Verdict: PASS.
