# R08 Drift Audit

- Proved all 4 martingale factor bounds (`[0,1]` under null) in Lean 4 via MathHarness (`C33b442fab2`, `Cf35ef97aa2`, `C1fad1aa226`, `Cbf7df49f19`).
- Derived exact finite operational `M_l` caps from real v1.2 `direct192` `a_moves`; bottleneck lane is `gomoku15_omok` (mean n/M=0.228).
- 10,000-run MC simulation confirms `B=192` fails power/validity; preliminary powered target `B=None` (to be finalized in C08 pilot).
- Exact learning sign-only N=49 (wins>=33, p=0.010647, power=0.988340).
- Verdict: PASS.
