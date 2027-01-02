# QUARTZ v1.3 Alpha-9 (`A9`) — Performance-First Goal Record, Audit Remediation & All-Game Verification

## 1. Goal Evolution (`단일원리 -> 성능 우선`)
- The early frozen `docs/THESIS.md` single-principle-only framing (`BQ++` standalone composition) was superseded and achieved in late-stage development (`Origin166–174 -> v1.2/v1.3 -> QuartzProd / QuartzVoiLc174 / Alpha`) via a **performance-first (`성능 우선`) mathematical controller + feedback-only CPU observer + game-agnostic `GameState` certificate** architecture.
- Updated `docs/THESIS.md` and `docs/CLAIM_LEDGER.md` accordingly so the unwired legacy `BQ++` wrapper is recorded as `DEPRECATED` rather than an open blocker.

## 2. Audit Defects Remediated
1. **`[BLOCKER-02]` Claim-Draw Self-Cancel Fix**: `compute_tactical_fact174` compares the `0.0` FIDE draw claim against the best **visited non-draw continuation sibling** `Q(s, a)` (falling back to `pre_search_eval_value` = `gpu_root_v`), eliminating the `0.0 < -0.05` dead trigger (`0/418` fired in `A8`). Zero magic constants (`alt_v < 0.0`).
2. **`[BLOCKER-03]` & `[MAJOR-04]` Game-Agnostic `GameState` Hooks & Deadline Accounting**: Added `GameState::is_claimable_draw_state` and `GameState::certify_forced_loss_in_two_defenses`, deleted post-response JSON re-parsing (`annotate_chess_tactical_fact`), and compute `tactical_fact` inside `dispatch_lane_move174` **before** `format_shared_move_response174` stamps `request_wall_ns` / `request_deadline_miss`.
3. **`[MAJOR-03]` Git-Object Historical Source Lineage**: Added `tools/v13/a9_sources.py` + `docs/research/quartz-alpha9-20270102/source_lineage.json` resolving `alpha.2`, `alpha.6`, `alpha.7`, and `alpha.8` blobs directly from immutable Git commit trees without copying `.before` snapshots into `docs/research/`.
4. **`[MAJOR-01]` & `[MINOR-03]` `SF1000` Power Governance, `{[%emt ...]}` PGN Timing, & Intermediate Stockfish Rungs**: Added `MIN_CUTOFF_PAIRS = 64` (`power_summary` + `require_cutoff_power=True` in `a9_cycle.permit`), canonical `{[%emt H:MM:SS.mmm]}` per-move PGN validation, and deterministic fixed-seed `DilutedStockfishOpponent` rungs (`sf1320_eps55`, `sf1320_eps30`) bridging `[random .. sf_1320 .. sf_1450]`.
5. **`[MAJOR-02]` & `[MINOR-02]` Chess RL Sliding Replay Buffer, Competitive Curriculum, Discounted Targets, & 2-Fold Search Cycle Avoidance**: Added 4-round sliding replay buffer (`REPLAY_WINDOW_ROUNDS = 4`), 3-epoch `AdamW(lr=1e-4, wd=1e-4)` training, discounted MC outcomes (`gamma = 0.985`), balanced 50% self-play + 50% competitive curriculum (`sf_dil` / `sf_1320`), and descendant 2-fold game-history repetition detection in `Chess::terminal_status`.
6. **`[MAJOR-05]` & `[MINOR-01]` Clock Launcher, Volatile `/tmp` Worktree, & Hardware Docs**: Added `--launcher` to `tools/v13/a7_clock.py` (wired in `a8.sh` and `a9.sh`), archived `/tmp/quartz_anchors_0101` (`c3f3b575`) to `archive/quartz-anchors-20270101` and pruned the worktree, and updated `AGENTS.md` / `GEMINI.md` to actual host specs (`RTX 3070 Ti 8192 MiB`, `31.2 GiB RAM`).

## 3. All-Game Engine Fixes (8 Game Families)
- **TicTacToe**: Rust `idx_to_move` legality check, `apply_move` assertion guarding Zobrist hash; server simultaneous-winner rejection; Python `TicTacToeGameAdapter.apply_move` strict validation.
- **Othello (`6x6`, `8x8`)**: Added Python `OthelloGameAdapter` and `OthelloEncoder` matching Rust `Othello<N>`.
- **Connect4 / Gravity (`7x6`)**: Fixed `Gravity::from_board_checked` simultaneous-winner / already-won rejection; implemented `board_state_record()` (42-cell `0/1/2`); added Python `Connect4GameAdapter` & `Connect4Encoder`.
- **Hex (`5x5`)**: Fixed `Hex::from_board_checked` simultaneous-winner / already-won rejection; implemented `board_state_record()` (25-cell `0/1/2`); non-panicking `outcome()`; added Python `HexGameAdapter` & `HexEncoder`.
- **Gomoku (`7x7`/`9x9`) & Gomoku15 (`Freestyle`, `Standard`, `Omok`, `Renju`, `Caro`)**: Fixed `idx_to_move` legality checks (including `O(1)` Renju/Omok Black forbidden rejection), `apply_move` assertions, `tt_hash` geometry/variant isolation (preventing cross-variant collisions on shared `lane_id = 8`), and server simultaneous-winner validation.
- **Go (`5x5`–`19x19`, `CN`/`JP`/`KR`)**: Replaced broken `eye_count < 2 && !touches_edge` territory heuristic in BOTH Rust `src/games/go.rs` and Python `quartz/game_adapters.py` with pocket-enclosure & seki-safe dead-group cleanup (fixing both dead corner/edge groups and 1-stone throw-in territory wipeouts!). Fixed Rust `idx_to_move` & `apply_move` assertions, Python `GoGameAdapter.apply_move` atomic legality validation, and `GoEncoder.legal_mask` pass bit.
- **Chess & Chess960**: Descendant 2-fold game-history repetition detection inside `search_claim_root_ply` (fixed critical off-by-one `self.history[..=game_end]` -> `self.history[..root_idx]` caught by end-to-end A9 test before binary freeze, which otherwise marked every ply-1 child as a draw) plus `GameState` hooks.

## 4. Measured Live Verification (`mcts_demo` SHA-256 `1c52805e68997676b8b6ec271e1bb965fc5746ad29e6c8809332f45674419bc8`)
- **Rust Release Tests (`--test-threads=1` for wall-clock tests)**:
  - default: `962 passed; 0 failed; 89 ignored` (3.17s)
  - `--features idea-foundry`: `1003 passed; 0 failed; 89 ignored` (3.42s)
- **Multi-Oracle Python Adversarial Suite (`tests/test_all_games_adversarial.py`, `tests/test_v13_a9.py`)**:
  - `13 passed in 5.01s` covering all 8 game families vs `OpenSpiel`, `Pons c4solver`, `GNU Go --japanese-rules`, `python-chess DeadChessBoard`, simultaneous-winner server rejection, cross-variant `Gomoku15` `tt_hash` isolation, `SF1000` power/EMT/diluted rungs, fail-closed lineage check, `permit` 64-pair guard, and `a7_clock` launcher pin.
- **3-Generation GPU RL Campaign (`a9_engine01`: `N1 -> N2 -> N3`, RTX 3070 Ti)**:
  - `N1` (`33404b031027`): `new=2499`, `replay=2499`, `sf_dil=4W/2D/2L`, `sf=0W/0D/8L`, `clone=4W/9D/3L`, `proof_test={mse:0.9620, mean_pos:+0.0090, mean_neg:-0.0318, sign:23, order:11}`, `panel_elo=+120.41` (`score=0.6667`, `25W/14D/9L`)
  - `N2` (`0ecba4daa6fe`): `new=2459`, `replay=4958`, `sf_dil=3W/4D/1L`, `sf=0W/0D/8L`, `clone=3W/9D/4L`, `proof_test={mse:0.9469, mean_pos:+0.0249, mean_neg:-0.0314, sign:20, order:10}`, `panel_elo=+120.41` (`score=0.6667`, `26W/12D/10L`)
  - `N3` (`ae12565f9d9e`): `new=2335`, `replay=7293`, `sf_dil=3W/3D/2L`, `sf=0W/0D/8L`, `clone=3W/9D/4L`, `proof_test={mse:0.8722, mean_pos:+0.0535, mean_neg:-0.0969, sign:23, order:11}`, `panel_elo=+210.72` (`score=0.7708`, `29W/16D/3L`)
- **Value Separation & Bias-Variance Decomposition (`VALUE_SEPARATION.json`, `quiet.gz`: `n=307`, `mean_z=-0.019544`, `quiet_zero_mse=0.058632`)**:
  - `N1`: `quiet_mse=0.056766` (**below zero baseline**), `mean_v=-0.0197`, `std_v=0.0560`, `corr=+0.1709`, `proof3_raw_top1=2/64`
  - `N2`: `quiet_mse=0.061749`, `mean_v=-0.0145`, `std_v=0.0787`, `corr=+0.0717`, `proof3_raw_top1=2/64`
  - `N3`: `quiet_mse=0.073446`, `mean_v=-0.0374`, `std_v=0.1269`, `corr=+0.0201`, `proof3_raw_top1=3/64`
  - Prior baselines (eliminated unrestricted-SF negative bias `-0.13` to `-0.57`): `E2_A8=0.098214` (`mean_v=-0.1862`), `F2_A7=0.125954` (`mean_v=-0.2601`), `G1=0.155077` (`mean_v=-0.1306`).
  - `search_certified_facts`: `192/192` mate_certified, `192/192` loss2_certified (`384/384`, `certified_mse=0.0`).
- **Claim-Draw Integration (`CLAIM_DRAW_INTEGRATION.json`)**:
  - `losing_two_queens_down_3fold`: `claim_draw=true` (`exact_value=0.0`, `counterfactual_alt_value=-0.0204`, `best_visited_non_draw_sibling_q`)
  - `winning_two_queens_up_3fold`: `claim_draw=false`
  - `opening_cycle_equal_3fold`: `claim_draw=false`
  - `losing_two_queens_down_50m` (`half=100`, 3-piece `K+QQ vs k`): `claim_draw=false` (`pre_search_eval_value=+0.1418`, honest out-of-distribution limitation of middlegame 8-ply raw value head when no non-draw search sibling exists)
- **Stockfish 19 Calibration (`SF19_CALIBRATION.json`, `0f83d24cc46d2c66...` vs preserved SF16 `00628bd9c9855c1b...`)**:
  - Upstream Stockfish 19 (`SFNNv16` QAT `nn-1a298aa575a0.nnue`, `~3650` CCRL full Elo; locally `17W/9D/6L`, `score=0.6719`, `ΔElo=+124.50` at `8ms/move`) changed `PawnValue` from `126` (SF16) to `208` without rescaling `Skill::pick_best`'s `/128` noise divisor.
  - Empirically calibrated onto legacy Stockfish 16 `{1320, 1450, 1600}` (`7` edges × `16` pairs, `1` component, `rms_edge_prob_residual=0.05127`, `max_triad_elo_curl=196.368`):
    - `sf19_1320` → **`effective_anchor_elo = 1249.92`** (`se=49.36`, `p*(1000 | 1249.92) = 0.191754` vs nominal `0.136807`)
    - `sf19_1530` → **`1433.97`** (`se=29.64`)
    - `sf19_1600` → **`1562.17`** (`se=37.09`)
- **Sealed 64-Pair `SF1000` Campaign on Stockfish 19 (`SF1000_AUDIT.json`, `SF1000.pgn`)**:
  - `128` games (`64` pairs) vs `Stockfish 19 UCI_Elo=1320` (`effective_anchor_elo=1249.92`, `stockfish_full_elo=3650`), `6,907` `{[%emt H:MM:SS.mmm]}` PGN timestamps, `void=false`, `sufficient_cutoff_power=true`
  - `score=0.0234` (`3W/0D/125L`), calibrated `sf_elo=602.00`, **`sf_elo_interval=[4.70, 877.58]`** (nominal `[74.78, 947.66]`), `below_target=true`, `sf_1000=false`, `claim_draw_fires=0`
- **Calibrated Multi-Rung Stockfish 19 `SF_LADDER.json` (`diagnostic_only=true`, `1` connected component, `13` edges, `rms_edge_prob_residual=0.054842`, `max_triad_elo_curl=254.729`, `human_elo=null`)**:
  - `random`: `46.52 ± 133.96`
  - `sf1320_eps55`: `451.10 ± 73.69`
  - `F2 (A7)`: `621.59 ± 85.49`
  - `N3 (A9)`: `657.09 ± 67.90` (direct `N3 vs F2 = 3W/9D/4L`, `N3 vs E2 = 4W/10D/2L`, `N3 vs sf1320_eps55 = 10W/6D/0L`, `N3 vs sf1320_eps30 = 3W/3D/10L`, `N3 vs sf_1320 = 0W/1D/15L`, `N3 vs random = 15W/1D/0L`)
  - `E2 (A8)`: `668.56 ± 86.48`
  - `sf1320_eps30`: `790.03 ± 76.50`
  - `sf_1320`: `1269.26 ± 107.87` (anchor `1249.92`, residual `+19.3`)
  - `sf_1530`: `1446.74 ± 130.46` (anchor `1433.97`, residual `+12.8`)
  - `sf_1600`: `1530.05 ± 152.42` (anchor `1562.17`, residual `-32.1`)
- **Real-Clock GPU UCI Probe (`UCI_CLOCK_A9.json`)**:
  - Launcher: `tools/v13/a9_uci.sh` (`171ee772...`), `backend=CUDA`, `deadline_miss=False` across searched moves (`normal`: `6.52ms`, `black`: `6.55ms`, `claimable`: `6.55ms`, `mate`: `0.076ms` `mate_in_1`), clean `stop`/`short`/`automatic`/`expired` handling.

Authority remains `HOLD` (`promotion=false`, `human_elo=null`).
