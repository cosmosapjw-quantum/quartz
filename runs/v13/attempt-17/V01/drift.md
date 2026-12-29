# V01 Drift Audit (attempt-17)

- Clean RC binary `44517e397a3cd27f...` re-verified D03 fault matrix (`all_ok=true`).
- `G_PROD_04` standard `search` 8ms gate: `max_lane_p95_us=7660.82`, `>12ms=0`, `block0=0`, `VRAM=1098.0 MiB` (`1418 MiB, 8192 MiB`).
- Standard `search`-scope direct arena vs v1.2.0 (`Gen2-174`): `3456` games, 7-family macro `0.5193`, Connect4-excluded 6-family macro `0.5043` (kept separate from G01 P8).
- Verdict: VERIFIED.
