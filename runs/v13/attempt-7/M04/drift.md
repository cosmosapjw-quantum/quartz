# M04 Drift Audit (attempt-7)

- `version_v13_vs_v12_includes_controller_and_transport`: games=36, macro=0.6161, p95=6.5826ms, max=6.777ms, gt8ms=0.0000, sims=838.9 vs 420.0
- `controller_prod_vs_fixed_v13`: games=36, macro=0.7054, p95=6.5869ms, max=6.8407ms, gt8ms=0.0000, sims=1052.3 vs 481.2
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.5714, p95=6.5859ms, max=6.9494ms, gt8ms=0.0000, sims=859.3 vs 886.3
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.6071, p95=7.7964ms, max=12.2718ms, gt8ms=0.0497, sims=88.5 vs 94.7
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: VERIFIED.
