# R08 Drift Audit (attempt-3)

- Recomputed historical `k=9, B=1800` chess Chernoff upper bound: `1.981e-27` (`< 1.981e-27`).
- Verified `M_l > max_n` across all 97,200 historical v1.3 games (`0` natural cap hits).
- Locked `next_k=15` (`1/alpha=4800`), `learning_k=10` (`min_all_wins=13` vs `planned_panels=80`).
- New sizing formula `H-R08-DRIFT-LOWER`: chess `p_alt=0.02` expected/necessary at `B=2400`: `1.007`; `p_alt=0.005`: `1.51`.
- Note: final `B_per_stratum` and simultaneous MC lower bound `>=0.80` are gated prospectively in `B06` and independently reviewed in `B10`!
- Verdict: VERIFIED.
