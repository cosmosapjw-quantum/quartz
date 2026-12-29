# B06 Drift Audit (attempt-4)

- Registered prospective `power.json` (`k=17`, grid=`[192, 1200, 1800, 2100]`, lengths=`[1, 4]`, hazards=`[1e-09, 1e-08]`, `reps=10000`, `M_chess=400, M_go9=640`).
- `hazard.json` SHA-256: `9f86b86a014838ab350550dabc3b9c22481785617c4cb1cf50fdf9430aa23bd3` (transparent CP 95% bound `1.72e-06` over `1746239` historical requests disclosed!).
- Rejected naive `min(marginal_power)` (`0.85` vs joint `0.7225`).
- Verdict: VERIFIED.
