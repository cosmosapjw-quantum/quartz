# D02 Drift Audit (attempt-4)

- Implemented `QZ173B01`/`QZ173R01` 48-byte headers with `conn_epoch`, `call_seq`, `deadline_mono_ns`, FNV-1a `input_order_hash`, and 5x `u64` timing trailer.
- Non-blocking `SOCK_NONBLOCK` `connect_bounded173`, `try_lock_for` deadline mutex, `MLOCK_ONFAULT` sparse writable pin, and pre-cache-commit deadline check.
- Removed `pipe.cache.set_weights_digest(resp.weights_digest)` auto-mutation and enforced atomic full-batch validation.
- Verified 18/18 live GPU cells (`Combo171` & `Gen2-174` x 9 lanes): `errors=0`, `max_cell_rtt_p95_ms=6.9223`, `max_cell_rtt_max_ms=7.8993`.
- Verdict: VERIFIED.
