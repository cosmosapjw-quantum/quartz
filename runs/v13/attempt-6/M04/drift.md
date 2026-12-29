# M04 Drift Audit (attempt-6)

- `version_v13_vs_v12_includes_controller_and_transport`: games=36, macro=0.6071, p95=6.6546ms, max=9.2635ms, gt8ms=0.0009, sims=699.9 vs 403.1
- `controller_prod_vs_fixed_v13`: games=36, macro=0.7143, p95=6.7306ms, max=7.0109ms, gt8ms=0.0000, sims=798.6 vs 410.8
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.5089, p95=6.7103ms, max=8.2278ms, gt8ms=0.0010, sims=637.1 vs 641.3
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.6071, p95=9.9682ms, max=13.7682ms, gt8ms=0.0781, sims=88.5 vs 94.7
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: VERIFIED.
