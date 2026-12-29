# M04 Drift Audit (attempt-8)

- `version_v13_vs_v12_includes_controller_and_transport`: games=36, macro=0.5982, p95=6.5459ms, max=6.701ms, gt8ms=0.0000, sims=816.8 vs 401.3
- `controller_prod_vs_fixed_v13`: games=36, macro=0.625, p95=6.5377ms, max=6.6641ms, gt8ms=0.0000, sims=991.3 vs 472.1
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.5804, p95=6.5327ms, max=6.779ms, gt8ms=0.0000, sims=898.2 vs 899.0
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.6071, p95=7.7081ms, max=10.4895ms, gt8ms=0.0485, sims=88.5 vs 94.7
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: VERIFIED.
