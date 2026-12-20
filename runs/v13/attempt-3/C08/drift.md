# C08 Drift Audit (attempt-3, k=3)

- Calibrated `shared_load.py` (`k_burst=5`).
- Isolated worker cores `[0, 1, 12, 13]` vs arena server cores `[2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20]` (disjoint from shared load `9` and `10,11`).
- Piloted 4 P8 strata x 16 dev rounds each (64 rounds = 1,152 dev games) on repaired QZ173 vs v1.2.0 with `next_legal_count==0` draw handling.
- 10,000-run MC joint power at `k=3` (`1/alpha_3=240`, `min_B_tail=799`) recommends `B_per_stratum=1100` (`est_g01_hours=6.72h`).
- Verdict: PASS.
