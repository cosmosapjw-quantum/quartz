# G01 Drift Audit (attempt-5, k=5 — FAILED/ABORTED)

- Aborted at round `776/1400` of `Combo171_low` (`go9_cn`, step `39`, `evaluator_call_failed`: `gpu QZ173 recv failed: unix read deadline exceeded`).
- Flushed `781,825` moves before abort with `gt100ms_rc=0`, max RTT `19.09 ms`, round-750 `mean_score=0.4943`.
- External `rec_microphysics` `cargo test` burst coincided with `31 GiB` swap usage.
- Partial raw trace preserved under `raw/G01_k5_attempt5_failed/Combo171_low/`; advancing exposed `k=5` to `k=6` after fixing all 4 root causes.
