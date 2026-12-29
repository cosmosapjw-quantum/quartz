# B01 Drift Audit (attempt-1)

- Scanned 14 historical `G01_*` schedule files without modifying historical `journal.jsonl`.
- Detected 3-way identical `prefix100_sha256` group among `k=9` shared aborted copies: ['G01_k9_Combo171_shared_metroflow_abort_20261227_1404/schedule.jsonl', 'G01_k9_Combo171_shared_paused_20261227/schedule.jsonl', 'G01_k9_Combo171_shared_vivado_abort_20261227_1216/schedule.jsonl'].
- Detected incomplete/corrupt gzip streams: ['G01_k9_Combo171_shared_paused_20261227/moves.jsonl.gz'].
- Conservatively burned 2 unverified post-`k=9` starts (`attempt-12/C08`).
- Locked `next_k = 15` (P8 confirmation) and `learning_k = 10` (learning confirmation).
- Exposed opening counts by lane: {'chess': 371, 'go9_cn': 3433, 'gomoku15_omok': 4052, 'gomoku7': 2175, 'gravity_connect4': 49, 'hex5': 586, 'othello6': 12, 'othello8': 12, 'tictactoe': 9}.
- Verdict: VERIFIED.
