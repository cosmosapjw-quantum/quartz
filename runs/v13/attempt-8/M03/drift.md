# M03 Drift Audit (attempt-8)

- Verified distinct-binary virtual-clock parity across all 9 lanes (`mismatches=0`) and 1-block `B-off` equivalence `{'tictactoe': {'chosen_equal': True, 'sims_equal': True, 'blocks_eq_1': True}, 'gomoku7': {'chosen_equal': True, 'sims_equal': True, 'blocks_eq_1': True}}`.
- Evaluated `quartz_prod` vs `fixed` on repaired D02 `QZ173` transport across 72 P8 dev games (`macro_score=0.7143`, `max_rtt_prod=6.797ms`).
- Observer legality probe across four budgets passed (`observer_legality_ok=true`).
- Decision: retain simpler default `quartz_prod` + `D02` deadline transport (no unverified predictor added).
- Verdict: VERIFIED (optional predictor rejected for default path).
