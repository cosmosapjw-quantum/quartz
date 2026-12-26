# M04 Drift Audit

- `transport_v13_vs_v12_prod`: games=36, macro=0.5714, p95=6.6814ms, max=7.4493ms, gt8ms=0.0000, sims=729.7 vs 381.5
- `controller_prod_vs_fixed_v13`: games=36, macro=0.6786, p95=6.6895ms, max=7.0242ms, gt8ms=0.0000, sims=769.5 vs 415.0
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.4107, p95=6.7179ms, max=7.5339ms, gt8ms=0.0000, sims=722.0 vs 745.8
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.6071, p95=10.0955ms, max=17.3624ms, gt8ms=0.1254, sims=89.3 vs 94.7
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: PASS.
