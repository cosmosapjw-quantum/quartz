# M04 Drift Audit

- `transport_v13_vs_v12_prod`: games=36, macro=0.5625, p95=6.529ms, max=6.7809ms, gt8ms=0.0000, sims=428.5 vs 449.6
- `controller_prod_vs_fixed_v13`: games=36, macro=0.6875, p95=6.5279ms, max=6.7689ms, gt8ms=0.0000, sims=445.4 vs 469.6
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.6071, p95=6.5192ms, max=6.711ms, gt8ms=0.0000, sims=399.1 vs 411.3
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.6071, p95=7.9882ms, max=10.4037ms, gt8ms=0.0509, sims=89.3 vs 94.7
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: PASS.
