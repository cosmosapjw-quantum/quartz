Staging inputs for the v1.1.0 gate re-run (2026-12-15). Symlinks point to the original run directories.
Substitutes for inputs removed by the 2026-12-14 storage cleanup:
- prev168/chess_test.jsonl.gz = copy of quartz_origin169_option_20261212_run/p0_chess_tsign.jsonl.gz
  (same schema); prev168/chess_fixed.jsonl.gz and chess_event.jsonl.gz are empty. The Origin168 chess
  held-out files are not in any backup found.
- run167/legacy-gomoku7-mcts_demo165.jsonl and legacy-go9_cn-mcts_demo165.jsonl were regenerated with the
  published v1.0.1 binary (sha256 d9879607...): QUARTZ165_V5_EB=1 OMP_NUM_THREADS=1 mcts_demo --hetero139 LANE test.
  They are not the pinned Origin165 traces (recorded sha256 2e73b01e... and 15e9ffd6...), which were removed;
  v1.0.1 matched those traces with 0 field mismatches (Origin174 attempt-3 C04 parity.json).
