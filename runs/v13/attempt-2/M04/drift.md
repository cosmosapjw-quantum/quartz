# M04 Drift Audit

- `transport_v13_vs_v12_prod`: games=36, macro=0.4464, p95=6.6881ms, max=7.1402ms, gt8ms=0.0000, sims=396.2 vs 385.4
- `controller_prod_vs_fixed_v13`: games=36, macro=0.6786, p95=6.6661ms, max=6.9625ms, gt8ms=0.0000, sims=403.2 vs 432.2
- `observer_ctm_vs_stat_v13_prod`: games=36, macro=0.5, p95=6.6354ms, max=6.9788ms, gt8ms=0.0000, sims=406.9 vs 396.4
- `virtual_clock_prod_vs_fixed_v13`: games=36, macro=0.5, p95=8.2437ms, max=14.1377ms, gt8ms=0.0624, sims=91.0 vs 94.5
- Default shipping path pruned to D02 repaired QZ173 transport + mathematical `quartz_prod` + frozen models/observers.
- Verdict: PASS.
