# QUARTZ 1.3.0 production server

The Linux x86-64 server retains [API 1.1](../v1.1.0/API_CONTRACT.md). Both `--version` and `{"cmd":"version"}` now report `1.3.0` (`api_version: "1.1"`). The two supported shipping GPU checkpoint families remain `Combo171` (`fit171_p0_s1711_alloc_spread.pt`) and `Gen2-174` (`fit174_gen2_s1941_mean.pt`) paired with their 7 bundled LOFGO `PlasticCTM` observers. Experimental training runs (`H1` covariance-direction reader and multi-generation explorations) do not replace either shipped checkpoint without a separate full release approval.

## Changes from v1.2.0

- **Deadline-propagated Unix IPC (`QZ173B01`/`QZ173R01`)**: Negotiated via worker `hello` `"protocol": "QZ173"` with `conn_epoch`, per-call `call_seq`, FNV-1a `input_order_hash`, host `CLOCK_MONOTONIC` nanosecond deadlines on optional follow-up calls, and 5× `u64` worker timing trailers (no 32-bit saturation). Legacy `QZ170` workers remain supported for single-in-flight compatibility; unknown protocol strings are rejected without silent downgrade.
- **Non-blocking socket I/O and stream isolation**: Replaced blocking reader/writer duplicates in `src/mcts/coevol166.rs` with a single non-blocking `libc::poll` deadline-recomputing Unix connection. Any timeout, EOF, partial frame, `expired_skipped`, or validation mismatch immediately disposes the connection so late responses cannot contaminate subsequent requests or cache state.
- **Atomic full-batch response validation**: Removed untrusted `pipe.cache.set_weights_digest(resp.weights_digest)` auto-mutation and `.zip()` truncation. Item count, legal-policy vector length, finiteness, value bounds, probability non-negativity, and normalization are verified for the whole batch before inserting into `StaticGpuCache166`.
- **Mandatory root error honesty vs optional prefetch skip**: Mandatory Stage-0 root failures under `require_evaluator=true` return explicit `evaluator_call_failed` instead of silently falling back to CPU `ShortRollout`. Optional Stage-0 Tier-12 and mid-search PV calls are deadline-gated (`D_work - H_rem`) and counted via `optional_skipped` and `late_dropped`.
- **Non-blocking worker TX buffers**: The v1.3 Unix worker (`tools/v13/worker_v13.py`) uses per-peer bounded `EVENT_WRITE` queues so a slow peer cannot stall other peers or the event loop.
- **Read-only offline encoder helper**: `--coevol166 planes` encodes canonical `(planes, legal, player, finished, outcome_p1)` directly from the audited `src/games` ruleset (preserving historical provenance vs `aa2e1332` while recording audited `P3` rule fixes in `docs/research/quartz-v13-release-20270102/`) for leak-free training/eval tooling without altering `--server` search behavior.
- **Production CLI tools & zero-hyperparameter Elo**: Added `quartz-uci` (orthodox Chess & Chess960 Shredder-FEN, `Move Overhead`, explicit `--allow-cpu-fallback`), `quartz-migrate` (checkpoint finiteness & SF16→SF19 campaign protocol migration preserving sealed source receipts), and `quartz.multiparty_elo` (zero-hyperparameter Tarjan-SCC Ford MLE, Gauss-Markov anchor covariance propagation, `human_elo=null`).
- **Audited 8-game-family engine fixes (`P3`)**: Fixed all 12 P1 defects across Rust and Python, including game-agnostic `counterfactual_unclaimed_continuation` + `certify_bounded_forced_outcome` for the losing 50-move claimable-draw counterexample, Orthodox Chess perft suite, Go 2×2 *yonmoku-nakade* scoring, `last_out_ptr` plane-encoder aliasing, Othello 4-plane parity, and strict `chess`/`chess960` raw-`board` rejection.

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
- Latency and joint score certifications for the optional P8 profile (`budget_scope="request", budget_us=8000, budget_reserve_us=1250, hard_budget=true, require_evaluator=true`) are strictly scoped to the measured Linux workstation (AMD Ryzen 9 5900X 12c/24t, 31.2 GiB RAM, NVIDIA GeForce RTX 3070 Ti 8192 MiB VRAM, Driver 620.73.04, PyTorch 2.11.0+cu128), tested low/shared load contracts, tested opening distributions, and packaged checkpoints/observers. Zero observed `>100ms` calls is an empirical observation, not an absolute real-time guarantee.
- The mathematical controller (`src/mcts/controller166.rs`) remains the sole decision-maker for actions, stopping, and budgets using shared fixed analytical thresholds across all 7/8 game families (zero per-game Optuna tuning; *not* claimed literally parameter-free — strictly zero-hyperparameter applies to `quartz.multiparty_elo`). CPU neural networks (`PlasticCTM`) serve strictly as read-only statistical observers; no teacher distillation is used.
- Keep diagnostic tracing flags (`QUARTZ_V12_BLOCK_LOG`, `QUARTZ_V12_RULES_PROBE`, `Q170_TRACE_LATENCY`) disabled during timed production serving.
- Unsupported or unresolved optional research claims (including `human_elo=null` and any unmet `SF1000` or host-idle `G01` confirmation gates) are recorded transparently in `GATE_REPORT_V13.json` and excluded from production claims.
