# G01 Drift Audit (attempt-1, k=1, FAILED)

- Pre-run idle check violated ARENA.md §2.2: `mean_cpu_util_pct=15.27%`, `arena_cores_0_8_mean_cpu_util_pct=17.86%` (concurrent host 24-thread `rustc` burst).
- Completed 395/550 rounds (7,124 games, 202,582 RC moves) in `Combo171_low` with `rc_gt100ms=0`, max completed RTT `14.621 ms`, every lane `ceil_p95 <= 6.980 ms`, `gt8ms_rate <= 0.00359`.
- Failed at round 395 `chess` step 110: mandatory Stage-0 root exceeded `10.50 ms` `poll_dl` and returned explicit `evaluator_call_failed` (zero silent fallback).
- Raw files preserved under `raw/G01_attempt1_failed`. Confirmation counter permanently advances `k=1 -> k=2` (`1/alpha_2=120`, `B>=750`).
- Verdict: FAILED.
