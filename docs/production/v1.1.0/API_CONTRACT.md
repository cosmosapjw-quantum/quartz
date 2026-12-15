# QUARTZ `mcts_demo --server` request contract, API 1.1 (release v1.1.0)

The server reads one JSON object per line on stdin and writes one JSON object per line on
stdout, in request order. Parsing is RFC 8259 strict: duplicate keys, trailing characters and
non-object lines are rejected with `error_code = "invalid_json"`. A line must start with `{`.

Every error has the form `{"error": "<message>", "error_code": "<code>"}`. The server keeps
running after an error. Unknown keys are ignored; known keys with the wrong type are errors.

`mcts_demo --version` prints `mcts_demo 1.1.0 (quartz server api 1.1)`.

## 1. Commands

| `cmd` | Purpose |
|---|---|
| `move` (default when `cmd` is absent), `search` | Choose a move for a position |
| `configure_prod` | Attach the GPU evaluator socket, evaluator file, observer, Rapfi; clear caches |
| `sample_openings` | Deterministic opening set for a lane (`lane`, `n_pairs` 1..2048, `seed`) |
| `version` | `{"name":"quartz-mcts","binary":"mcts_demo","version":"1.1.0","api_version":"1.1"}` |
| `tt_stats` | Transposition-table pool counters |
| `quit` | Stop the server |

`selfplay`, `chess_state`, `chess_apply`, `foundry_capabilities` and the binary QIPC frames are
internal research interfaces. They are not part of this contract.

## 2. Move requests: position

`game` is required (v1.0.1 silently used `gomoku15`; v1.1.0 returns `missing_game`).

| `game` values | Position fields | Side-to-move rule |
|---|---|---|
| `tictactoe` | `board` (9 cells, -1/0/1) and/or `moves` (cell indices) | stone parity |
| `gravity_connect4` | `board` (42 cells, row 0 fills first) and/or `moves` (columns) | stone parity |
| `hex5` (no swap rule) | `board` (25) and/or `moves` | stone parity |
| `gomoku7` | `board` (49) and/or `moves` | stone parity |
| `gomoku15`, `gomoku15_free`, `gomoku15_free_fair`, `freestyle`, `freestyle_fair`, `gomoku15_std`, `standard`, `gomoku15_omok`, `omok`, `gomoku15_renju`, `renju`, `gomoku15_caro`, `caro` | `board` (225) and/or `moves`; `fair_opening` (not with Renju) | stone parity |
| `othello6`, `othello8` | `moves` only; a raw `board` without `moves` is rejected | from history |
| `chess`, `chess960` | `fen` or `chess960_index` (0..959, not both), then `moves` (UCI) | from FEN/history |
| `go9`, `go9_cn`, `go9_jp`, `go9_kr`, `go13*`, `go19*` | `board` (values 0/1/2) and/or `moves`; `go_ruleset`, `go_scoring`, `komi`, `allow_suicide`, `passes` (0..2), `ko_point`, `black_caps`, `white_caps` | from board or history |

Player encoding: `1` moves first and `-1` second in every game except Go, which uses `1`
(black) and `2` (white). In chess `1` is white.

Rules for `player` (new in v1.1.0):

1. With a raw `board`, `player` is required and is the side to move in that board
   (`missing_player` otherwise). Moves in `moves` are then played on top of the board.
2. In the stone-parity games the board alone fixes the side to move: equal counts mean
   player 1, one extra player-1 stone means player -1, anything else is `invalid_board_state`.
   A `player` that disagrees is `player_parity_mismatch`. A set-up position that alternating
   play cannot reach (a puzzle or study diagram) is accepted with `"setup_position": true`, which
   skips this check only; `player` is still required.
3. Without a raw board, `player` is optional; when present it must equal the side to move after
   `moves` (`player_mismatch` otherwise). v1.0.1 ignored it.

## 3. Move requests: search control

| Field | Default | Meaning |
|---|---|---|
| `controller_mode` | `quartz_prod` if `QUARTZ173_PROD=1` or `QUARTZ174_PROD=1`, else `baseline` | `quartz_prod`, `quartz_voi_lc174`, `fixed`, `baseline`/`legacy` |
| `budget_us` | 8000 (50..60,000,000) | Time budget in microseconds |
| `budget_scope` | `"search"` | `"search"`: `budget_us` bounds the search loop only (v1.0.1 meaning). `"request"`: the budget runs from the moment the request line was read; parsing and position set-up time plus `budget_reserve_us` are subtracted before the search starts |
| `budget_reserve_us` | 600 (0..60,000,000) | Only with `budget_scope="request"`: time left for applying the move and writing the response |
| `hard_budget` | `true` | Stop at the deadline (the first block always completes) |
| `virtual_clock_blocks`, `virtual_clock_step_ns` | absent | Deterministic virtual clock: `virtual_clock_blocks` blocks of `virtual_clock_step_ns` each |
| `iters` | 200 (1..1,000,000) | Without `budget_us` the search runs on a virtual clock of `ceil(iters/16)` blocks (1..64), each counted as 0.5 ms, so results are deterministic and wall time is not bounded. The baseline search uses `iters` as its iteration count |
| `seed` | 174 | Search seed |
| `ply` | from the position | Overrides the model ply |
| `require_evaluator` | from `QUARTZ174_REQUIRE_EVALUATOR` | Refuse to search without an attached evaluator (`evaluator_not_loaded`) |
| `evaluator` | lane default | `"rapfi"` routes gomoku15 lanes to Rapfi when attached |
| `include_visit_probs` | `false` | Add the root visit distribution |

`budget_scope="request"` needs a wall-clock search: send `budget_us` and no
`virtual_clock_blocks` (`invalid_budget_scope` otherwise). `budget_scope` and
`budget_reserve_us` are rejected for the baseline controller, which is iteration-bounded.
Client-side transport and JSON handling lie outside the server and are covered by neither scope.

## 4. Move responses

Production controllers return `move`, `chosen_idx`, `move_str`, `next_is_terminal`,
`next_outcome_p1`, `next_player`, `next_legal_count`, `iters`, `sims_total`, `blocks`,
`focus_blocks`, `gpu_blocks`, `search_path`, `controller_mode`, `evaluator_loaded`,
`evaluator_kind`, `evaluator_sha256`, `weights_digest`, `observer_kind`, `observer_sha256`,
`fpu_reduction`, `wall_ms` (search loop), `prefetch0_ms`, `block0_ms`, `block0_overrun`,
`deadline_miss` (search deadline), `early_stopped`, `root_value`, `hbar_eff`, `p_flip` and,
on request, `visit_probs`.

New in API 1.1: `api_version`, `clock` (`"virtual"` or `"wall"`), `budget_scope`, `budget_us`,
`search_budget_us` (the budget handed to the search), `request_wall_ms` (from reading the
request line to formatting the response) and, with `budget_scope="request"`,
`budget_reserve_us` and `request_deadline_miss`.

The baseline controller returns the v1.0.1 fields `move`, `move_str`, `hbar_eff`, `p_flip`,
`iters`, `search_path`, `controller_mode`, `evaluator_loaded`, `evaluator_kind`.

## 5. Error codes

| Code | Cause |
|---|---|
| `invalid_json`, `invalid_cmd`, `unknown_cmd` | Malformed line or command |
| `missing_game`, `invalid_game_type`, `unknown_game` | `game` absent, not a string, or unknown |
| `missing_player`, `invalid_player`, `player_parity_mismatch`, `player_mismatch` | See section 2 |
| `invalid_board_type`, `invalid_board_length`, `invalid_board_value`, `invalid_board_state`, `unsupported_raw_board_use_moves` | Board problems |
| `invalid_moves_type`, `invalid_moves_value` and the replay errors | Move history problems |
| `invalid_fen`, `invalid_chess960_index`, `conflicting_fields` | Chess position source |
| `terminal_state` | No legal move |
| `invalid_field_type`, `field_out_of_range` | Typed field checks (also for `configure_prod`) |
| `invalid_controller_mode`, `invalid_budget_scope` | Search control |
| `evaluator_not_loaded`, `configure_prod_failed` | Evaluator attachment |
| `renju_fair_opening_incompatible`, `sample_openings_failed` | Opening options |
| `illegal_move_produced` | Internal consistency check (never expected) |

## 6. Compatibility with v1.0.1

Requests that name `game`, send `player` with every raw board, and keep `player` consistent
with the position behave as in v1.0.1: under the default `budget_scope="search"` the search
code path, the budget it receives and its decisions are unchanged
(`docs/production/v1.1.0/GATE_REPORT.md`, decision parity). Requests that relied on the silent
defaults now receive an error that names the missing or conflicting field.
