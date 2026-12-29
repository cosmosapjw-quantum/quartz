# M04 Drift Audit (attempt-5)

- `version_v13_vs_v12_includes_controller_and_transport`: games=36, macro=0.5982, p95=6.6017ms, max=7.2236ms, gt8ms=0.0000, sims=792.6 vs 403.1
- `controller_prod_vs_fixed_v13`: games=36, macro=0.7054, p95=6.6565ms, max=7.0597ms, gt8ms=0.0000, sims=821.1 vs 417.4
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.5357, p95=6.6198ms, max=7.0724ms, gt8ms=0.0000, sims=789.2 vs 803.4
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.6071, p95=8.8293ms, max=13.1529ms, gt8ms=0.0698, sims=88.5 vs 94.7
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: VERIFIED.
