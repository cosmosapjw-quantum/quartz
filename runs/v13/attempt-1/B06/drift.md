# B06 Drift Audit (attempt-1)

- Registered prospective `power.json` (`k=15`, grid=`[192, 1200, 1800, 2100]`, lengths=`[1, 4]`, hazards=`[1e-09, 1e-08]`, `reps=10000`, `M_chess=400, M_go9=640`).
- `hazard.json` SHA-256: `14a6ea7a79ea1dc980157b9b6da7a03497874a0912337c50ce3aa5f362392824` (transparent CP 95% bound `1.72e-06` over `1746239` historical requests disclosed!).
- Rejected naive `min(marginal_power)` (`0.85` vs joint `0.7225`).
- Verdict: VERIFIED.
