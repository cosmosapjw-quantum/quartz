# C05 Drift Audit (attempt-2)

- Verified `arena_adapter.py` isolated server/worker pairing, `next_player` turn tracking (handles Othello passes & odd-ply openings), and strict `visit_probs` move validation across TTT, Othello6, Chess, Go9.
- Verified `train_adapter.py` real server-request P8 round-trip and composite cache key rejecting 3ms/alias/n_games-only reuse.
- Verdict: VERIFIED.
