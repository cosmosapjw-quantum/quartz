# C08 reserve: persistent native allocator transport

Date: 2026-12-06, Asia/Seoul. New producers: `allocation_stream157.rs` and `stream157.py`. Original `allocation157.rs` and `shadow157.py` remain byte-identical.

The first actual sampled-head study includes full current-gradient scoring, a Gram factorization, native allocation, importance-corrected SGD and diagnostic bookkeeping at every step. Its recorded cost exposes the overhead of starting one native process per update. This reserve repairs that concrete execution boundary and measures whether the repair helps; it does not change the allocation objective or probability law.

## Exact numerical kernel and transport contract

The new Rust source retains byte-identical copies of the original helper functions and the complete parser/normalization/scalar-kappa/objective computation block. `kernel_identity()` checks these blocks against the preserved original source. The output formatting changes from printing once to returning a string; the same fields and floating expressions are retained. A newline-terminated whitespace-token frame is evaluated by the same kernel and produces one JSON response line. The server flushes every response, handles multiple requests in one process, and fails closed on invalid, truncated or oversized frames. EOF cleanly terminates the process.

For the actual experiment, the Python consumer calls the original `shadow157._sampled_head` and `_allocate` functions. Only that module's runtime subprocess transport reference is rebound to the persistent client, then restored. The source files and the global subprocess module are untouched. The saved initial head, features, targets, legal mask, teacher-cost proxy and common uniforms come directly from each source-bound `HEADS157.npz`.

At every one of the 48 updates, the newly computed current-gradient stdin must equal the original saved stdin byte for byte. The persistent response must equal the original one-shot response in every field except `elapsed_ns`. The original sampling, importance correction, SGD arithmetic and evaluation then run unchanged. The final trace dictionaries, final head array bytes and heldout direct-policy outputs must equal the originals exactly.

## Proposition: probability transport preserves the trajectory

Fix the initial finite numerical state, feature/target arrays, uniform variates, legal-mask operations and deterministic update implementation. Suppose two allocator transports return the same finite probability vector at every identical current-gradient input. At step zero the heads agree. If they agree at step `t`, their deterministic score/Gram construction receives the same arrays and produces the same request. Equal probability vectors and common uniforms produce the same sampled indices and importance corrections. The unchanged SGD expression therefore produces equal heads at step `t+1`. Induction gives equality of the entire finite trajectory. For floating computation this statement is conditional on the same deterministic operation sequence; actual source-bound stdin, output, trace and array-byte checks verify that condition on all tested lanes.

The theorem is about preserving an already-defined algorithm under a transport change. It provides no independent learning or strength reward. Those observations are aliases of the original sampled-head consumer.

## Measured cost boundary

The timed sampled phase begins before server creation and ends after server shutdown and `wait`. It includes all 48 original gradient/Gram/scoring/importance-SGD updates, request/response work, exact per-frame parity audits, the original call-log write and the server's collected CPU. Because the server remains alive across queries, per-query waited-child CPU is incomplete; the **phase total after `wait`** is authoritative. Nested timers are retained as diagnostics and are not added to that total.

Source loading/validation, final output comparisons, archive writing, compiler build and the complete materialized study cost are also retained, separately from the matched sampled-phase comparison. Each lane is compared with its original one-shot `sampled.costvar.cost.cpu_ns`; that earlier boundary already included every process startup and wait. The comparison is a later observed run against a historical isolated run with the same 48 updates and exact outputs. It is not a simultaneous randomized benchmark, and no uncertainty interval is inferred from a single lane timing.

If `S` is startup/termination overhead and `K_t` the same kernel/scoring/update work, the execution model changes approximately from `48S + sum_t K_t` to `S + sum_t K_t + communication + parity-audit overhead`. A positive speed gain requires the saved startup work to exceed the new framing/communication/audit cost. This is a conditional motivation; the measured phase CPU, including negative cases, decides the outcome.

The planned complete reserve has 23 additional sampled-head fits, 1,104 updates/frames and 23 server processes. Successful receipts must establish those actual counts and exact trajectory equivalence. Only `STREAM157.json` and its hashed lane reports establish execution; the presence of this source/document does not.

## Separate harness admission

The frozen `analyze157.py` and primary analysis outputs are not modified. `harness157.py` independently validates the completed stream summary, producer/kernel/binary identities, original shadow reports/heads/calls, new head/call archives and all 23 lane costs. It creates one supplemental **cost** event, `stream_vs_oneshot`, with six equally weighted game families and the matched sampled-phase estimand. C08 receives that event only when its candidate is chronologically registered.

The original cost-variance-versus-uniform result remains attached to C01 with its observed slowdown. A possible stream-versus-one-shot improvement cannot erase that failure, propagate to historical ancestors, or become a claim of superiority to uniform sampling. The new stream event adds no learning or strength credit, since all its heads are exact aliases of the original cost-variance heads.

The command `stream157.py self-test` compiles the native source and checks three consecutive valid frames against the actual original binary, including zero-mean and all-zero cases, plus invalid/truncated-frame failure. `stream157.py run` then executes the full source-bound reserve. Both commands run only outside the campaign's controlled cost windows, with outer invocation costs retained by the orchestrator.
