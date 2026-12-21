# C08 Drift Audit (attempt-8, k=6, chess cap=680, go9_cn cap=900, uncaged workers)

- Calibrated `shared_load.py` (`k_burst=5`).
- Isolated worker cores `[0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20]` vs arena server cores `[2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20]` (disjoint from shared load `9` and `10,11`).
- Sealed 3-ply/4-ply `g02_league` role (32 distinct clusters/lane) alongside P8/search/thesis roles.
- Piloted 4 P8 strata x 32 dev rounds each (128 rounds = 2,304 dev games) on repaired QZ173 (85ms mandatory root grace) vs v1.2.0 with `next_legal_count==0` draw handling.
- 10,000-run MC joint power at `k=6` (`1/alpha_6=840`, `min_B_tail=1477`) recommends `B_per_stratum=1500` (`est_g01_hours=8.93h`).
- Verdict: PASS.
