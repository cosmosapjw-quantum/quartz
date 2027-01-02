# R01–R10 / M01–M04 / L01–L04 / C01–C10 / D01–D03 / G01–G03 / V01 Release Blocker Map

Audited against branch `research/quartz-v13-a9-20270102` (`HEAD = 3eaf5847144579e620c95771d206f498369c3321`, pinned `v13_rc` binary `1f3229dbcfa1080f984b1373f4266e87bd6eaa284f64417b3668e13a03c37ef0`) by two independent read-only online-Gemini research subagents (`edd05f2a` and `b6b13d16`). Machine-readable index: [R_C_RELEASE_BLOCKER_MAP.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/research/quartz-v13-release-20270102/R_C_RELEASE_BLOCKER_MAP.json).

## Cross-Cutting Findings

1. **`no_src_games_edits` Legacy Spec Conflict**: [PRODUCTION_GATES_SPEC.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/production/PRODUCTION_GATES_SPEC.json) (preserved **byte-untouched**) pins `src/games/` frozen at `aa2e1332`. On `HEAD 3eaf5847`, 5 files (`chess.rs`, `go.rs`, `gomoku.rs`, `gomoku15.rs`, `tictactoe.rs`) carry audited `A7–P3` rule bugfixes (e.g., losing 50-move claimable draw, Go 2×2 *yonmoku-nakade*, `last_out_ptr` aliasing). Both legacy (`FAIL` on `aa2e1332` diff) and amended `v1.3.0` P3-audited status are recorded explicitly in `GATE_REPORT_V13.json`.
2. **Permanent Exposure Counter (`k`) Alignment**: Advanced from stale `R01/R08/R10` (`15 / 10`) to `confirmation_k = 17`, `learning_k = 11` per `recovery-v2/journal.jsonl` `B06 attempt-4`.
3. **Zero-Tunable Precision**: `quartz/multiparty_elo.py` is literally zero-hyperparameter (`ELO_SCALE=400`, `k_factor=None`, `edge_prior=0`, `ridge=0`, `draw_parameter=None`). By contrast, `src/mcts/controller166.rs` uses shared fixed analytical thresholds across all game families (zero per-game Optuna tuning, not literally parameter-free).
4. **Observer-Only Isolation**: `PlasticCTM` (`src/mcts/observer166.rs`) is confirmed read-only and unable to override controller decisions (`src/mcts/coevol166.rs:2710-2779`).
5. **External Host Load Blocking `G01`**: 6 external Python processes (`loadavg ~8.14`, `~22 GiB` swap) physically block `g01_joint_p8.py`'s `<= 5%` idle-host precondition for the `~10.93h` `B=1800` 4-stratum confirmation. No external processes are killed.
6. **`L03` `go9_cn` Cap Fix**: Raised `SELFPLAY_MAX_PLIES["go9_cn"]` to `360` in [l02_architectures.py](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/tools/v13/l02_architectures.py) (tested in `tests/test_p4_packaging_and_migration.py`).

## Node Matrix Summary

| Group | Resolved / Validated | Partial (Needs RC Re-Run or Post-Release) | Blocked / Missing |
|---|---|---|---|
| `R01–R10` | `R03`, `R04`, `R07` | `R01`, `R02`, `R05`, `R06`, `R08`, `R09` | `R10` (superseded by `v1.3.0` re-lock) |
| `M01–M04` | `M01`, `M02` | `M03`, `M04` | — |
| `L01–L04` | — | `L01`, `L02` | `L03` (powered `k=11` rerun), `L04` (frozen RC rerun + Go MSE disclosure) |
| `C01–C10` | `C01`, `C02`, `C03` | `C04`, `C05`, `C07`, `C08` | `C06` (legacy `no_src_games_edits`), `C09`, `C10` (RC bundle built in Wave 5) |
| `D01–D03` | `D01` | `D02`, `D03` | — |
| `G01–G03`, `V01` | — | `G02`, `G03`, `V01` | `G01` (host-idle `~10.93h` confirmation at `k>=17`) |
