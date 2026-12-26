# L04 Drift Audit (attempt-7, FAILED)

- Failed at `sp174.build_leak_free_eval_subset` with `ValueError: empty_rows: lane=tictactoe`.
- Root cause: under the 256-block KKT `QuartzProd` wall-clock policy, 1-ply `sample_openings("tictactoe")` spans only 3 `D4` symmetry orbits (`0` disjoint from `Origin171 Gen0`'s 64 `D4` orbits). Deterministic minimax play visited only 33 `D4` orbits in `p800_mg_eval_g0_qtz`, 100% overlapping `Origin171 Gen0 (64) U p801_mg_gen1 (51)`, leaving `0` disjoint `tictactoe` eval rows.
- All other 8 lanes retained `133..600` leak-free terminal rows (`othello6=322`, `othello8=600`, `gravity_connect4=425`, `hex5=133`, `chess=600`, `gomoku7=256`, `gomoku15_omok=600`, `go9_cn=600`).
- Raw panels preserved intact under external `raw/L04_a7`.
- Remediation: partition the 56 non-Gen0 3-ply `tictactoe` `D4` orbits into disjoint `eval(24)` and `train(32)` pools prior to self-play generation (`LEARNING.md` §1) and rotate to `F01(14)/V01(13)/L03(8)/L04(8)` without modifying `src/`.
- Verdict: FAILED.
