# G01 Drift Audit (attempt-3, k=3) — FAILED

- Attempt `k=3` (`B_per_stratum=1100`, `rc_commit=551338bf7ee1c238c004b015169c370973c18525`, `rc_binary=dffdd56ca991571304aaf4a6da010e2bec4e2b7c54ae78b06cc7961b607116b1`) aborted at `Combo171_low` round 72 `go9_cn` step 237 with `evaluator_call_failed` (`gpu QZ173 recv failed: unix read deadline exceeded`).
- Completed partial data archived to external raw storage (`raw/G01_attempt3_failed/Combo171_low`, 37,067 RC moves): `gt100_rc=0` across all 9 lanes, `p95<=6.893ms`, and 5/9 lanes had 0 moves >8ms (`gomoku15_omok`, `gomoku7`, `othello6`, `othello8`, `tictactoe`).
- Root cause: external `cargo test --locked -p metroflow-rust --test q14_cycle_guard` spawned 4 concurrent `rust-lld` linker processes directly on CPU cores 1 and 13 (pinned GPU worker SMT pair `[0,1,12,13]`, `load1=9.28`), exceeding the overly tight `10.50ms` (`work_dl + 3.75ms`) mandatory Stage-0 root poll deadline in `src/mcts/coevol166.rs`.
- Verdict: `FAILED` (`k=3` permanently consumed; remediation invalidates `D02..V01` to raise mandatory-root hang-safety poll timeout to `65.0ms` while keeping optional Tier-12/PV deadline at `work_dl - 1.10ms = 5.65ms`).
