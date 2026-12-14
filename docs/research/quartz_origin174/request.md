# R03 — Formal Request Denotational Semantics & Canonical 9-Lane State Validation

## 1. Drift Watchdog
Checked against `15f3a1986a00d548d3da56dab8233b336e931aee` (`QUARTZ = Q-value Uncertainty-Adaptive Root-risk Tree search, Zero-tunable`); game-agnostic shared state contract across all 9 lanes.

## 2. Denotational Equivalence & Total Error Algebra

Let $\mathcal{J}$ be the set of single-line UTF-8 RFC 8259 JSON objects, and let $\sim_{\text{RFC8259}}$ identify two strings $s_1, s_2 \in \mathcal{J}$ whenever they parse to identical JSON object maps (modulo whitespace before/after `:`, `,`, `[`, `]`, `{`, `}`, key ordering, and valid unicode escapes) with **no duplicate object keys**.

- **Proposition R03.1 (Semantic Quotient Invariance)**: A single-pass typed `serde_json` parser with duplicate-key rejection $\mathcal{P}: \Sigma^* \to \text{Result}\langle\text{ValidatedMoveRequest}, \text{RequestError}\rangle$ satisfies:
  $$s_1 \sim_{\text{RFC8259}} s_2 \implies \mathcal{P}(s_1) = \mathcal{P}(s_2).$$
- **Proposition R03.2 (Absence vs Malformation Separation)**:
  - If optional state fields (`board`, `fen`) are **absent** (`None`), $\mathcal{P}$ constructs the canonical initial position of `game`.
  - If `board` or `fen` is **present** (`Some(v)`), any type error, wrong length, out-of-range piece value, invalid player, invalid FEN, illegal Renju+fair_opening combination, or out-of-range integer overflow **MUST** return `Err(RequestError)` -> `{"error": "...", "error_code": "..."}` and **NEVER** silently fall back to `Initial`.
- **Proposition R03.3 (Terminal & Post-Search Legality Soundness)**:
  - If `state.is_terminal()`, `--server` returns an explicit structured terminal error/no-move response (`"error_code": "terminal_state"`), never fabricating a move.
  - Before emitting a chosen move `mv`, `--server` verifies `legal_moves(&original_parsed_state).contains(&mv)`. Substituting `leg[0]` on an invalid index is strictly forbidden.
- **Counterexample (Why Checking Legality Against Mis-Parsed State Fails)**:
  In Origin173 `[P0-01]`, `"board" : [1,1,0,-1,-1,0,0,0,0]` produced `misparsed_board = [0; 9]`. Move `0` is legal on `misparsed_board` (`misparsed_board[0] == 0`), yet **illegal** on `true_board` (`true_board[0] == 1`). Legality must be verified against the exact parsed state and parsing failure must abort before search!

## 3. Per-Lane Canonical State Requirements (All 9 Lanes + Variants)

| Lane / Game Name(s) | Required Canonical Fields (when explicit) | Validation Rules & Forbidden Inputs |
| :--- | :--- | :--- |
| `tictactoe` | `board` (`len==9`, values in `{-1,0,1}`), `player` in `{-1,1}` | Reject wrong length, invalid values, terminal board |
| `othello6` | `board` (`len==36`, values in `{-1,0,1}`), `player` in `{-1,1}` | Handle mandatory pass action (`36`) cleanly; reject terminal |
| `othello8` | `board` (`len==64`, values in `{-1,0,1}`), `player` in `{-1,1}` | Handle mandatory pass action (`64`) cleanly; reject terminal |
| `gravity_connect4` | `board` (`len==42`, values in `{-1,0,1}`, gravity-consistent), `player` in `{-1,1}` | Reject floating pieces violating gravity or full/terminal board |
| `hex5` | `board` (`len==25`, values in `{-1,0,1}`), `player` in `{-1,1}` | Reject wrong length, invalid values, already-connected terminal board |
| `chess`, `chess960` | `fen` (valid 6-field FEN: placement, side, castling, EP, halfmove, fullmove) + optional `moves` UCI history (preserves repetition) | Reject invalid FEN, illegal UCI history move, terminal (mate/stalemate/75-move/5-fold/insufficient) |
| `gomoku7` | `board` (`len==49`, values in `{-1,0,1}`), `player` in `{-1,1}` | Reject wrong length/values, terminal 4-in-a-row or full board |
| `gomoku15`, `gomoku15_omok`, `gomoku15_freestyle`, `gomoku15_renju` | `board` (`len==225`, values in `{-1,0,1}`), `player` in `{-1,1}`, `fair_opening` | Reject `renju` + `fair_opening=true`; enforce RIF forbidden moves for Black in `renju`; reject terminal |
| `go9`, `go9_cn`, `go19`, `go19_cn` | `board` (`len==size*size`, values in `{0,1,2}`), `player` in `{1,2}`, `ruleset`, `scoring`, `komi`, `passes` (`0..=2`), `ko_point`, `black_caps`, `white_caps`, optional `moves` history | Reject invalid board length/stone value, `passes >= 2` terminal, invalid `ko_point >= size*size` |

## 4. Salvaged Element & Novel Construction
- **Salvaged**: Existing `Chess::from_fen`, `Go::from_board_with_options`, `Gomoku15::from_board` constructors in `src/games/*` + `mcts_server_parsers.rs` isolated test module.
- **Novel Construction**: Duplicate-key-rejecting single-pass typed `MoveRequest` algebra over all 9 lanes eliminating both pre-colon whitespace bugs and silent fallback masking simultaneously.
- **Code Consumer & Observable**: `src/mcts_server_parsers.rs`, `src/mcts_server.rs` -> `C02` (`probe_server.py` 40/40, `tests/test_origin174_server.py`).
