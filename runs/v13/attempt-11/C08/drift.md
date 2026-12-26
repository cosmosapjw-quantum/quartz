# C08 Drift Audit (attempt-11, k=9, 256-block KKT QuartzProd, chess cap=680, go9_cn cap=900, mlock workers, disjoint cores)

- Calibrated `shared_load.py` (`k_burst=6`).
- Isolated worker cores `[0, 1, 2, 12, 13, 14]` vs arena server cores `[3, 4, 5, 6, 7, 8, 15, 16, 17, 18, 19, 20]` (disjoint from shared load `9` and `10,11`).
- Sealed 3-ply/4-ply `g02_league` role (32 distinct clusters/lane) alongside P8/search/thesis roles.
- Piloted 4 P8 strata x 32 dev rounds each (128 rounds = 2,304 dev games) on repaired QZ173 (85ms mandatory root grace) with `gc.freeze()` workers vs v1.2.0.
- 10,000-run MC joint power at `k=9` (`1/alpha_9=1800`, `min_B_tail=1542`) recommends `B_per_stratum=1800` (`est_g01_hours=11.46h`).
- Verdict: PASS.
