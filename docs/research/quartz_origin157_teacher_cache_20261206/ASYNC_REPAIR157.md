# Origin157: denied physical admission releases its virtual reservation

Date: 2026-12-06 Asia/Seoul. Status: **implementation-verified within the native fixture scope below**. Source mutation is confined to six added lines in `src/mcts_server.rs::process_job_tick`. No Git/index operation was performed by the implementing agent.

## Failure and repair

`prepare_iteration_async()` reserves the selected edge path before the caller attempts to acquire a physical evaluator credit. Previously, if `credit.try_acquire()` returned `None`, the prepared selection was dropped while its stored virtual-visit/value pair remained on every selected edge. No pending job owned those reservations. `CreditPermit::drop` could not repair the discrepancy because this branch had acquired no permit.

The denied-admission branch now calls `remove_vl(step.applied_vl.0, step.applied_vl.1)` once for every element of that selection's path, then takes the existing `break`. The branch does not submit an evaluation, obtain/release a physical credit, increment launched/completed work, expand the leaf or backpropagate a fabricated result. The admitted and immediate-completion branches are unchanged.

This is the smallest direct repair of the attached FRG R07 counterexample. The expected arithmetic at each completed tick is

\[
V(e)=\sum_{p\in\mathrm{pending}:e\in p}\Delta V_p(e),\qquad
C+|\mathrm{pending}|=K,
\]

for this single-job fixture. During preparation a transient selected path also owns a reservation; the denial branch must remove it before returning. Removal uses the stored pair, not a newly computed virtual-loss policy. Thus this change also handles a path whose depth-dependent virtual loss differs between its edges. Computational overhead is one bounded path walk only on denied admission.

## Actual red → green evidence

The regression runner copies the current production MCTS/game modules byte for byte and extracts the current credit/job structs, counters and complete `process_job_tick` function using unique source anchors. It compiles the actual production `BatchStdioEval`, `AsyncEvalTicket`, selector and backup logic. Every copied module and extracted function is hashed in each receipt. The fixture tail and runner identities are also recorded; there is no hand-reimplemented tick in the regression.

| Item | Original red | Patched green |
|---|---:|---:|
| Source SHA256 | `148eadef5dfb34462c0ef0f547ef61f9a5621f076701dc781e9a804d388dcd31` | `1548a7a1629ab7228afe8775cfa72f641533c79010778fcb8cab0b918f27a35a` |
| Native build exit | 0 | 0 |
| Native executable exit | 101, assertion failed | 0 |
| Build seconds | 5.120135 | 5.119971 |
| Runtime seconds | 0.007531 | 0.031683 |
| First VvisitOnly snapshot | virtual visits3, pending-owned visits2 | virtual visits2, pending-owned visits2 |
| Physical admission | pending2, credit0, capacity2 | pending2, credit0, capacity2 |
| Meaning | Actual behavioral failure confirmed | Scoped regression passed |

Both snapshots were taken on branch `research/quartz-origin157-teacher-cache-20261206`, HEAD `1f42544f9d8152211da845eef6640c0f9e07c6c3`; the server change was uncommitted while tested. The red runner intentionally returns0 only after confirming the expected native assertion exit101 and the specific3-versus2 conservation defect. Its zero exit is not an assertion that the original search was correct.

The patched native fixture tests three modes: `VvisitOnly`, `Fixed` (nonzero virtual visits and values), and `Disabled`. Each uses a real one-action, nonterminal `GameState`, capacity2 and per-job softcap3:

1. Two evaluations are admitted; a third selection is physically denied. Every edge reservation equals the sum owned by the two pending selections.
2. Four further ticks encounter the same denied admission. They neither accumulate an orphan nor change committed counts/values, leaf expansion or root state.
3. One admitted selection is completed through the production `complete_iteration_async` API with a declared finite result. This is a direct completion control; it does not claim a broker reply. Exactly one committed root/edge visit appears, one credit returns, and the selected leaf becomes expanded.
4. A subsequent tick admits a depth2 path and denies the next prepared depth2 path. The pending paths have lengths1 and2. Four more denial ticks conserve both edges and leave committed state unchanged.
5. Fixture-only explicit teardown removes only admitted pending reservations and drops their actual permits/tickets. All virtual visits/values return to zero, all physical credits return, and the saved committed `N/W/M2` and node values remain bit-identical to the pre-teardown state.

There are24 repeated-denial checks across three modes. In Fixed mode the initial virtual value is2, the deeper live path values are2 and1, and teardown returns both to zero. Disabled mode remains at zero. These checks discriminate cancellation from fake backpropagation and from accidentally releasing an admitted path twice.

The initial fixture setup had a private-field accessor error (`root_state` versus the public `root_state()` method). It was corrected before the accepted red run. A successful native red run also exposed a multiline assertion-message parsing error in the Python receipt classifier; the parser was corrected, then the accepted red run was repeated. These setup diagnostics remain under the owned runtime directory and are not counted as evidence of a production defect.

## Reproduction and retained artifacts

Files in this research directory:

- `async157_regression.py`: source-binding, offline build, silent-pipe execution, specific red/green acceptance and identity receipts.
- `async157_fixture.rs`: native behavioral fixture using the extracted production function.
- `async157_Cargo.toml`, `async157_Cargo.lock`: pinned offline fixture dependencies inherited from the attached FRG native fixture.
- `ASYNC_RED157.json`, `ASYNC_GREEN157.json`: complete source manifests, build/run exits, observed states, binary/input identities and scope flags.

Run the current green regression from the research worktree:

```bash
python3 docs/research/quartz_origin157_teacher_cache_20261206/async157_regression.py --phase green
```

It uses `CARGO_BUILD_JOBS=2`, `cargo build --offline --locked -j2`, a fixture-owned copied cargo cache and target directory. Each invocation gets a fresh timestamped runtime directory. The initial cache is copied from the retained FRG fixture's `cargo_home`; `--cargo-cache PATH` can specify another populated cache. The local Rust toolchain and filesystem paths are explicit in the runner and receipts. No dependency download is attempted.

The accepted red snapshot is retained at `../quartz_origin157_teacher_cache_run_20261206/async157/red_1796494636497574775`; the accepted green snapshot is at `../quartz_origin157_teacher_cache_run_20261206/async157/green_1796494660766058123`. Reproducing red requires the recorded original server content in an isolated source tree. Running `--phase red` against the repaired source should refuse to classify it as the old defect.

## Scope, theory connection and drift watchdog

This repair restores the reservation premise used by J8's source-specific PUCT perturbation analysis. J8 also accounts for the parent's `n_total+vl_sum`; this repair is not a denominator-only mathematical approximation. No new strength, Elo, neural-evaluation reduction or theorem of eventual search improvement is asserted.

The main Origin157 teacher/cache experiment intentionally uses the retained native156 binary on its serial path; this source change is tested separately and is not retroactively credited with the serial study's results. It preserves the original compute-aware decision objective by removing unowned transient work rather than changing the root controller, search objective or training labels.

The regression deliberately leaves its real broker waiting on an open input pipe with **zero broker replies**, then exits the process without normal broker destructor joins. It does not test normal broker shutdown, a general `AsyncBatchJob` drop/cancellation API, panic unwinding, concurrent atomic interleavings, long-run floating accumulation or terminal/TT-cap immediate paths. Those paths are not modified. Source-wide tests and game strength are outside this bounded regression; the source binding and exact native function execution establish this specific repair.

Checkpoint: isolation checked; actual behavioral red and native green obtained; smallest mutation reviewed against source and receipts. Handed to the root for independent diff review, C03/C05 checkpoint publication and backup. Publication and backup remain root-owned.
