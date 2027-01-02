# Changelog

Release history of the QUARTZ production server (`mcts_demo --server`). Research rounds before
v1.0.0 are documented under `docs/research/`.

## v1.3.0 (2027-01-02 RC)

Server API 1.1 remains supported, along with the default `budget_scope="search"` and default `budget_reserve_us=600` contract. Adds:
- `QZ173B01`/`QZ173R01` Unix GPU transport with monotonic deadline propagation (`conn_epoch`, `call_seq`, FNV-1a `input_order_hash`, 64-bit timing trailer), non-blocking `libc::poll` socket I/O, immediate stream disposal on timeout/EOF/mismatch/expired_skipped, atomic full-batch response validation, explicit `evaluator_call_failed` reporting on mandatory root failure, and non-blocking per-peer worker TX buffers.
- Explicit SF16 → SF19 campaign migration (`quartz-migrate` / `tools/v13/a10_migrate.py`) preserving sealed `a9_engine01` `N3` weights, optimizer, RNG, replay, and receipts (`human_elo=null`).
- Zero-hyperparameter game-agnostic multi-party Elo evaluator (`quartz/multiparty_elo.py`, Tarjan SCC Ford MLE, Gauss-Markov anchor covariance propagation, `quartz-eval --multiparty`).
- Exhaustive all-8-game adversarial audit fixes (`P3`): game-agnostic `counterfactual_unclaimed_continuation` + `certify_bounded_forced_outcome` fixing the losing 50-move claimable-draw counterexample, Orthodox Chess perft suite, Go 2×2 bulky-four (*yonmoku-nakade* 2×2 case only) scoring, `last_out_ptr` plane-encoder aliasing, Othello 4-plane parity, strict `chess`/`chess960` raw-`board` rejection, and standalone `quartz-uci` CPU fallback (orthodox Chess + Chess960 Shredder-FEN + `Move Overhead` + `--allow-cpu-fallback`).
- Packaging & licensing: `python-chess` (`GPL-3.0+`) isolated as optional extra `quartz-mcts[uci]`; shipping `quartz-release.tar.gz` excludes `models_experimental/` by default (`--include-experimental-models` opts in); `sample_openings` `opening_hash` (`tt_hash()`) changed vs `v1.2.0` on `chess`, `gomoku7`, and `gomoku15_omok` (sampled move sequences unchanged; deduplication uses canonical `moves` SHA-256).
- Shipping `Combo171`, `Gen2-174`, and LOFGO `PlasticCTM` observers remain frozen. Experimental `A10` SF19 checkpoints are evaluated separately under `SF1000_AUDIT.json` (`sf_1000=false`). Release verdict remains `HOLD` (`RC_PACKAGE_VERIFIED`) pending `SF1000`, idle-host `G01` (`k>=17`), `L03`, and explicit `no_src_games_edits` sign-off. See [deployment and limitations](docs/production/v1.3.0/README.md) and `GATE_REPORT_V13.json`.

## v1.2.0 (2026-12-19)

Server API 1.1 remains supported. The transposition table groups probes by bucket and keeps cleared storage for reuse. Use `clear_tt_pool` to release that storage. The optional 8 ms request profile uses a 1,250 microsecond reserve. Default search and request budgets are unchanged. See [deployment and limitations](docs/production/v1.2.0/README.md).

## v1.1.0 (2026-12-15, release candidate)

Server API 1.1. Details: `docs/production/v1.1.0/`.

### Breaking
- A move request without `game` returns `missing_game` (v1.0.1 assumed `gomoku15`).
- A raw `board` without `player` returns `missing_player` (v1.0.1 assumed player 1).
- In tictactoe, gravity_connect4, hex5, gomoku7 and the gomoku15 variants the stone counts fix
  the side to move; a contradicting `player` returns `player_parity_mismatch`, impossible counts
  return `invalid_board_state`.
- A `player` sent with a move history must match it (`player_mismatch`); v1.0.1 ignored it.
- `fen` together with `chess960_index` returns `conflicting_fields`.
- Wrong types in `include_visit_probs` and in the `configure_prod` fields are errors
  (`invalid_field_type`) instead of being treated as absent.

### Added
- `budget_scope` (`"search"` default, `"request"`) and `budget_reserve_us` for move requests.
- `setup_position` (boolean) admits set-up boards that alternating play cannot reach, with an
  explicit `player`; `tests/test_controller_regression.py` sets it for its fixture positions.
- Response fields `api_version`, `clock`, `budget_scope`, `budget_us`, `search_budget_us`,
  `request_wall_ms`, and with request scope `budget_reserve_us`, `request_deadline_miss`.
- `version` command and `mcts_demo --version`.
- `rust-toolchain.toml` (rustc 1.100.1) and `tools/release/build_release.sh`, a path-independent
  build; `tools/release/clean_rebuild_check.sh`, `decision_parity.py`, `latency110.py`,
  `reanalyze_arena174.py`.

### Changed
- `[profile.release]` records `lto = false`, `codegen-units = 8`, the settings of the published
  binaries since v1.0.1, so tests and releases share one profile.
- Arena statistics (`tools/quartz174/arena.py`): opening-cluster bootstrap and Hoeffding units,
  SHA-256 lane seeds, run paths from `QUARTZ174_RUN` / `QUARTZ174_EXT_RUN`.
- `tools/quartz174/parity.py` writes to `QUARTZ174_RUN` / `QUARTZ174_DOC_OUT` when set.
- Versions: crate `mcts_demo` 1.1.0, Python package `quartz-mcts` 1.1.0.

### Unchanged
- Search, evaluator, observer and game code; models and observers. Under the default
  `budget_scope="search"` decisions equal v1.0.1 (decision parity).

### Corrections
- `docs/production/v1.1.0/CORRECTIONS.md`: Origin163–165 censoring, v1.0.1 arena opening reuse,
  the measured quantity of G_PROD_04, the unrecorded v1.0.1 compiler, bootstrap seeds, request
  defaults, test profile.

## v1.0.1 (2026-12-14) — `v1.0.1-quartz-origin174`, commit `8f7356b5`

First published production release (Origin174). Documents: `docs/research/quartz_origin174/`.

## v1.0.0 (2026-12-14) — `v1.0.0-quartz-origin173`, commit `b66c0388`

Tagged, superseded by v1.0.1 after two P0 and four P1 defects were found (Origin174 N00).
