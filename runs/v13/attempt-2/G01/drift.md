# G01 Drift Audit (attempt-2, k=2, FAILED)

- Stopped in `Combo171_low` round 12 (`gomoku15_omok` step 222, ply 224): Black's sole remaining empty square was Omok-forbidden (`next_is_terminal=false`, `next_legal_count=0`).
- `tools/v13/arena_adapter.py` checked only `next_is_terminal` and requested move 225, triggering `error_code=terminal_state`.
- Partial raw logs archived under `raw/G01_attempt2_failed`. Confirmation counter permanently advances `k=2 -> k=3` (`1/alpha_3=240`, `B>=850`).
- Verdict: FAILED.
