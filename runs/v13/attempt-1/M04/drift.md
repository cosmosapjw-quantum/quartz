# M04 Drift Audit

- `transport_v13_vs_v12_prod`: games=36, macro=0.375, p95=6.6435ms, max=7.0387ms, gt8ms=0.0000, sims=389.9 vs 388.8
- `controller_prod_vs_fixed_v13`: games=36, macro=0.75, p95=6.6673ms, max=6.9162ms, gt8ms=0.0000, sims=424.3 vs 455.7
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.4375, p95=6.6802ms, max=7.0333ms, gt8ms=0.0000, sims=417.2 vs 415.2
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.5, p95=8.5342ms, max=13.0949ms, gt8ms=0.0719, sims=91.0 vs 94.5
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: PASS.
