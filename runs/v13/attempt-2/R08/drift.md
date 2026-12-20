# R08 Drift Audit

- Proved all 4 martingale factor bounds (`[0,1]` under null) in Lean 4 via MathHarness (`C33b442fab2`, `Cf35ef97aa2`, `C1fad1aa226`, `Cbf7df49f19`).
- Derived exact finite operational `M_l` caps from real v1.2 `direct192` `a_moves`; bottleneck lane is `gomoku15_omok` (mean n/M=0.228).
- Used empirical v1.2 `direct192` 1-round 7-family score std=0.0856 (centered bootstrap, 10,000 MC sims).
- Confirmed `B=192` fails power/validity; preliminary 4-stratum x 9-lane powered target `B=600` (joint=0.8289, to be refined in C08 pilot).
- Exact learning sign-only N=49 (wins>=33, p=0.010647, power=0.988340).
- Verdict: PASS.
