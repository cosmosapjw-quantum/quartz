# V01 Drift Audit (attempt-5, FAILED)

- `D03` fault-injection recheck passed `21/21` (`fd_drift=0`).
- Standard `search`-scope direct arena vs v1.2.0 (`Gen2-174`): first 8 lanes (`tictactoe`, `othello6`, `othello8`, `gravity_connect4`, `hex5`, `chess`, `gomoku7`, `gomoku15_omok`) completed cleanly.
- On `go9_cn` (`pair=64, swap=1, opening_hash=49a33cc7e2331136b71614af8496e05a6bd5b735935aa56597d100585c8b9013`), the game reached `600` search moves (`602` plies, `pass_count=0`, `cap_hit=true`) with `1` legal action remaining (forced pass right at the operational `600`-move cap).
- Historical `G01_k4` (`7,200` `go9_cn` games) had already reached `586` moves (`margin=14`), creating real `cap_hit` risk across `11,200` `go9_cn` games in `G01_k5`.
- Action: Close `(V01, 5, FAILED)`, invalidate `C08..V01`, raise `go9_cn` `max_plies_cap` and `M_PER_ROUND` from `600` to `900` (`k=5` `g01_p8` unexposed), rotate `v01_search` seed to `v01-search-scope-a6`, re-run `C08 (6)` -> `F01 (7)` -> `V01 (6)`.
