# M04 Drift Audit (attempt-9)

- `version_v13_vs_v12_includes_controller_and_transport`: games=36, macro=0.6786, p95=6.6091ms, max=7.1586ms, gt8ms=0.0000, sims=779.4 vs 398.5
- `controller_prod_vs_fixed_v13`: games=36, macro=0.6875, p95=6.6176ms, max=6.8658ms, gt8ms=0.0000, sims=788.1 vs 397.0
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.5625, p95=6.6235ms, max=6.9317ms, gt8ms=0.0000, sims=836.1 vs 812.4
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.6071, p95=7.8021ms, max=11.9113ms, gt8ms=0.0497, sims=88.5 vs 94.7
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: VERIFIED.
