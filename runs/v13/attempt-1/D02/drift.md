# D02 Drift Audit

- Implemented `QZ173B01`/`QZ173R01` 48-byte headers with `conn_epoch`, `call_seq`, `deadline_mono_ns`, FNV-1a `input_order_hash`, and 5x `u64` timing trailer.
- Replaced blocking Unix reader/writer handles with single non-blocking `libc::poll` deadline-recomputing socket + immediate teardown on timeout/EOF/mismatch/expired_skipped.
- Removed `pipe.cache.set_weights_digest(resp.weights_digest)` auto-mutation and enforced atomic full-batch validation (no `.zip()` truncation).
- Mandatory root GPU failures return explicit `evaluator_call_failed` (zero silent CPU fallback); optional Tier-12/PV calls gated by `D_work - H_rem`.
- Verified 18/18 live GPU cells (`Combo171` & `Gen2-174` x 9 lanes): `errors=0`, `max_cell_rtt_p95_ms=6.9722`, `max_cell_rtt_max_ms=6.9773`.
- Verdict: PASS.
