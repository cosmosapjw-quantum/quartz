# B03 Drift Audit (attempt-1)

- Scanned 12 historical opening banks with exact symmetry-orbit keys.
- Cumulative cross-bank orbit overlaps detected: `gomoku7=3421`, `go9_cn=8822`.
- `k9_a11` overlaps: `gomoku7=237`, `go9_cn=300`.
- Separated finite lanes (`['gravity_connect4', 'othello6', 'othello8', 'tictactoe']`) from large 4-ply pools. Overlap injection rejected=`True`.
- Verdict: VERIFIED.
