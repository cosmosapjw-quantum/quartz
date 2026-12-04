# Origin152 external diagnostic panel

All 76 frozen attempts completed. The match command exited 0 after 174.018 s; the receipt audit exited 0 after 2.849 s with no integrity issues. External evidence has priority_score = 0. No game was rerun or extended, and no third-party engine was modified.

## Outcomes

| Panel | Attempts | W | D | L | Unscored |
|---|---:|---:|---:|---:|---:|
| core | 68 | 2 | 2 | 44 | 20 |
| specialist | 8 | 2 | 0 | 6 | 0 |

Baseline and adaptive each produced 2W/1D/25L/10 unscored over38 attempts. All38 matched color/lane pairs agree in status and WDL; 35 pairs have identical full histories. This single-opening diagnostic panel supplies no observed WDL advantage for either arm.

| Panel | Native lane | Opponent | W-D-L | Unscored |
|---|---|---|---:|---:|
| core | tictactoe | OpenSpiel | 0-2-2 | 0 |
| core | chess | Stockfish | 0-0-4 | 0 |
| core | chess960 | Stockfish | 0-0-4 | 0 |
| core | go5_cn | GNU Go | 2-0-2 | 0 |
| core | go9_cn | GNU Go | 0-0-4 | 0 |
| core | go9_jp | GNU Go | 0-0-4 | 0 |
| core | go13_cn | GNU Go | 0-0-0 | 4 |
| core | go13_jp | GNU Go | 0-0-0 | 4 |
| core | go19_cn | GNU Go | 0-0-0 | 4 |
| core | go19_jp | GNU Go | 0-0-0 | 4 |
| core | gomoku9 | Rapfi | 0-0-4 | 0 |
| core | gomoku15_free | Rapfi | 0-0-4 | 0 |
| core | gomoku15_std | Rapfi | 0-0-4 | 0 |
| core | gomoku15_renju | Rapfi | 0-0-4 | 0 |
| core | rapfi15 | Rapfi | 0-0-4 | 0 |
| core | gravity_connect4 | Pons | 0-0-4 | 0 |
| core | hex5 | MoHex | 0-0-0 | 4 |
| specialist | gomoku7 | NN7_X1_policy | 2-0-2 | 0 |
| specialist | rapfi15 | Rapfi_NNUE_policy | 0-0-4 | 0 |

## Preserved failures and scoring

All four MoHex processes exited -11 (SIGSEGV), while the native process exited0. Each opponent completed two moves and failed during its third genmove. The exact internal crash cause remains unresolved. Every committed Hex prefix passed OpenSpiel transcript/legal/player checks; no terminal Hex outcome was obtained. These are external-process failures with null outcomes, not native losses or observed rules disagreements.

| Cell | Native moves | External completed / attempted searches | Signal | Raw receipt |
|---|---:|---:|---|---|
| core_hex5_first_baseline | 3 | 2 / 3 | SIGSEGV | `/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_run_20261204/external152/core_hex5_first_baseline.json` |
| core_hex5_first_adaptive | 3 | 2 / 3 | SIGSEGV | `/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_run_20261204/external152/core_hex5_first_adaptive.json` |
| core_hex5_second_baseline | 2 | 2 / 3 | SIGSEGV | `/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_run_20261204/external152/core_hex5_second_baseline.json` |
| core_hex5_second_adaptive | 2 | 2 / 3 | SIGSEGV | `/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_run_20261204/external152/core_hex5_second_adaptive.json` |

MoHex binary: `/home/cosmosapjw/quantum/research/quartz_multigame_assets_20261130/mohex-build/src/mohex/mohex`, SHA256 `fbd353a300b31bb9da9f05f97099d60e0a201c648a9ad25bd475fc80db1c3f94`. The JSON result records each exact GTP/stderr path and hash, final typed history and last requests.

GNU Go:10 games reached final_score adjudication and2 ended in opponent resignation. Six final_score outcomes disagree with the native raw score; all10 adjudicated boards agree. The predeclared primary GNU judgment is retained, together with native raw values and dead/alive/seki diagnostics. The two core wins are go5_cn with native first; GNU made two moves and three search decisions, including resignation. No core win occurred before an opponent search, and no win occurred before an opponent move.

Go13/Go19 account for16 ply-censored attempts at the frozen128 extra-ply cap. Wall-censored games=0; Japanese-cycle voids=0. NN7 and Rapfi evaluator-only specialist rows remain labelled NN-only/no-search.

## Accounting and validation

Native known evaluator calls total 26359; unknown native counts0; unreported answered native searches0. MoHex has4 incomplete external search requests; this does not make its opaque internal evaluator work zero. Specialist opponents completed30 evaluator queries.

OpenSpiel verified complete transcript/legal/player/terminal/outcome parity for8 finished TTT/C4 games and prefix parity for4 failed Hex games. The post-run audit found0 integrity issues.

| Arm | Known native NN calls | Native operation CPU s | Reaped child CPU s | Recorded per-game wall sum s |
|---|---:|---:|---:|---:|
| baseline | 13235 | 3.345605 | 65.032024 | 76.832393 |
| adaptive | 13124 | 4.182638 | 64.684319 | 68.001183 |

Whole campaign plus audit: 176.867471s wall and 150.988918s reaped-child CPU. Native operation clocks are nested within child-process costs and must not be added again. Per-game clocks precede final receipt serialization; the campaign envelope includes it. Different histories and shared-host conditions make these aggregate arm costs descriptive, not a matched-context causal estimate.

## Shared host and identities

Before UTC 2026-12-04T12:57:55.052892+00:00: loadavg `33.95 105.86 74.15 3/5503 3186413`; IO PSI some/full avg10=42.60/40.36. After UTC 2026-12-04T13:00:52.088125+00:00: loadavg `9.84 63.75 63.37 5/5502 3194912`; IO PSI some/full avg10=2.27/2.06. Full CPU, memory and I/O PSI observations are preserved in C07_HOST_BEFORE.json and C07_HOST_AFTER.json. No unrelated process was modified.

Source commit `4aff64d02054de64e1f5ce9ac3112af568bfee82`; external source SHA256 `b7a21c9da0b5fa50f8ae1bd45bf0b41d8299f5a31be093daef427df49946af19`; native binary `ac831173d5d698bffb33488a0c315d0ac6a076407d767643b0aca5c066b28d63`.
Original PLAN SHA256 `78e39f94a009b3e5f7af3155ab015c8896caa38c2345429aba9b03e70d0e482f`; BINDINGS SHA256 `5a8f90be04fc8cc04eea4476306b7b7d557ef52c899658af3924b2b1c1e521ea`. Source/dependency amendments preserve the exact original opening panel. Both arms use the same actual M seed1525101 bytes for each lane.

Raw76 receipt paths/hashes, per-lane/engine/arm counts, engine/model identities, failures, primary/secondary Go scores and all summary artifacts are indexed in `EXTERNAL_RESULTS152.json`. Historical engines, historical models and source151 remain unchanged.
