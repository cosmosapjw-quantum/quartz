# C08 Drift Audit (attempt-4, k=4)

- Calibrated `shared_load.py` (`k_burst=5`).
- Isolated worker cores `[0, 1, 12, 13]` vs arena server cores `[2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20]` (disjoint from shared load `9` and `10,11`).
- Piloted 4 P8 strata x 16 dev rounds each (64 rounds = 1,152 dev games) on repaired QZ173 (65ms mandatory root grace) vs v1.2.0 with `next_legal_count==0` draw handling.
- 10,000-run MC joint power at `k=4` (`1/alpha_4=400`, `min_B_tail=848`) recommends `B_per_stratum=900` (`est_g01_hours=5.40h`).
- Verdict: PASS.
