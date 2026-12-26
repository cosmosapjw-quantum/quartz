# G02 Drift Audit (attempt-6, FAILED)

- Preserved raw run 1 at `$EXT/raw/G02_a6_run1_host_burst_err` (66 optional-call socket disconnect errors under external CPU storm on `SocketGpuServer174`).
- Clean-host retry preserved at `$EXT/raw/G02_a6`: all 2,560/2,560 games completed error-free, `BT Elo=+93.66` (CI95 lo `+70.54`), Rapfi freestyle `0.5846` / fair `0.5938`, `suite_2` `0.6256`, `suite_3` `0.6272`, `suite_4` `0.6116`, but `suite_1` (`wide169_prod_vs_fixed`) failed `per_lane_failures=1` on `gravity_connect4` (`W/D/L=9/3/20`, `score=0.3281 < 0.40`, `upper95=0.4375 < 0.50`).
- Root causes diagnosed:
  1. `src/mcts/coevol166.rs:2887` retained an unconditional legacy `if ctrl.blocks_done >= 64 { break; }` (`1,024` sims) ceiling even for `QuartzProd` under wall-clock `HardBudget`, violating Zero-Salvage KKT on fast lanes (`gravity_connect4` 2.84ms, `othello6` 2.21ms, `othello8` 3.33ms, `tictactoe` 0.74ms) and discarding 56%-72% of the 8.0ms budget.
  2. `tools/quartz174/worker174.py` `SocketGpuServer174._loop` lacked defensive `mux.unregister` / `peer.close` / parse exception handling on optional-call socket disconnects.
  3. `tools/v13/opening_bank.py` `_build_g02_league_role` used 450 random walks and insertion-order fallback when `v12_hashes` exhausted finite 3/4-ply pools instead of uniform canonical shuffling.
- Remediation: invalidate from `M03`, lift the legacy 64-block wall-clock ceiling to 256 guarded blocks strictly for `is_prod && hard_budget && vclock.is_none()` (650us block-entry pad / 600us sim pad for bonus blocks >= 64), harden `SocketGpuServer174`, enforce uniform canonical `g02_league` shuffling, and advance confirmation to `k=9`.
- Verdict: FAILED.
