# QUARTZ 1.3.0 production server

The Linux x86-64 server retains [API 1.1](../v1.1.0/API_CONTRACT.md). Both `--version` and `{"cmd":"version"}` now report `1.3.0` (`api_version: "1.1"`). The two supported shipping GPU checkpoint families remain `Combo171` (`fit171_p0_s1711_alloc_spread.pt`) and `Gen2-174` (`fit174_gen2_s1941_mean.pt`) paired with their 7 bundled LOFGO `PlasticCTM` observers. Experimental training runs (`H1` covariance-direction reader and multi-generation explorations) do not replace either shipped checkpoint without a separate full release approval.

## Changes from v1.2.0

- **Deadline-propagated Unix IPC (`QZ173B01`/`QZ173R01`)**: Negotiated via worker `hello` `"protocol": "QZ173"` with `conn_epoch`, per-call `call_seq`, FNV-1a `input_order_hash`, host `CLOCK_MONOTONIC` nanosecond deadlines on optional follow-up calls, and 5× `u64` worker timing trailers (no 32-bit saturation). Legacy `QZ170` workers remain supported for single-in-flight compatibility; unknown protocol strings are rejected without silent downgrade.
- **Non-blocking socket I/O and stream isolation**: Replaced blocking reader/writer duplicates in `src/mcts/coevol166.rs` with a single non-blocking `libc::poll` deadline-recomputing Unix connection. Any timeout, EOF, partial frame, `expired_skipped`, or validation mismatch immediately disposes the connection so late responses cannot contaminate subsequent requests or cache state.
- **Atomic full-batch response validation**: Removed untrusted `pipe.cache.set_weights_digest(resp.weights_digest)` auto-mutation and `.zip()` truncation. Item count, legal-policy vector length, finiteness, value bounds, probability non-negativity, and normalization are verified for the whole batch before inserting into `StaticGpuCache166`.
- **Mandatory root error honesty vs optional prefetch skip**: Mandatory Stage-0 root failures under `require_evaluator=true` return explicit `evaluator_call_failed` instead of silently falling back to CPU `ShortRollout`. Optional Stage-0 Tier-12 and mid-search PV calls are deadline-gated (`D_work - H_rem`) and counted via `optional_skipped` and `late_dropped`.
- **Non-blocking worker TX buffers**: The v1.3 Unix worker (`tools/v13/worker_v13.py`) uses per-peer bounded `EVENT_WRITE` queues so a slow peer cannot stall other peers or the event loop.
- **Read-only offline encoder helper**: `--coevol166 planes` encodes canonical `(planes, legal, player, finished, outcome_p1)` directly from frozen `src/games` (`aa2e1332`) for leak-free training/eval tooling without altering `--server` search behavior.

## Installation and rollback

Verify outer release checksums (`release-assets.sha256` and `SHA256SUMS`), extract `quartz-release.tar.gz` into a fresh empty directory, verify `CHECKSUMS.txt`, and smoke-test:

```sh
sha256sum --check --quiet CHECKSUMS.txt
./bin/mcts_demo --version
printf '%s\n' '{"cmd":"version"}' '{"cmd":"move","game":"tictactoe","moves":[],"iters":16,"seed":7}' '{"cmd":"quit"}' | ./bin/mcts_demo --server
```

Install side-by-side with `v1.2.0` (`quartz-release.tar.gz` SHA-256 `c78d3bc97fa0d3d388f15c37014c62583925879aae5b139bfd542adc6f141e31`, binary SHA-256 `d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e`). Never mix servers, workers, or assets across release directories. To roll back, drain in-flight requests, stop the v1.3.0 server and worker together, launch the verified v1.2.0 server and matching worker, and confirm version/model digests before routing traffic.

For a reproducible source rebuild, extract `source/quartz-source.tar` into an empty directory and execute `tools/release/build_release.sh` with the pinned Rust toolchain and `Cargo.lock`.

## Scope and limitations

- Default `budget_scope="search"`, default `budget_reserve_us=600` (when `budget_scope="request"`), and virtual-clock determinism are preserved.
- Latency and joint score certifications for the optional P8 profile (`budget_scope="request", budget_us=8000, budget_reserve_us=1250, hard_budget=true, require_evaluator=true`) are strictly scoped to the tested Linux host (Ryzen 9 5900X, 64 GiB RAM, RTX 3070 8 GiB), tested low/shared load contracts, tested opening distributions, and packaged checkpoints/observers. Zero observed `>100ms` calls is an empirical observation, not an absolute real-time guarantee.
- The mathematical controller remains the sole decision-maker for actions, stopping, and budgets; CPU neural networks serve strictly as read-only statistical observers; no teacher distillation or per-game tuning is used.
- Keep diagnostic tracing flags (`QUARTZ_V12_BLOCK_LOG`, `QUARTZ_V12_RULES_PROBE`, `Q170_TRACE_LATENCY`) disabled during timed production serving.
- Unsupported or unresolved optional research claims (documented in `approval.json` and the release notes) are excluded from production claims.
