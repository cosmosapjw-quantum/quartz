# Origin156 independent native/client integration review

Status: source review complete; no current frozen-campaign blocking defect found in the reviewed call paths. Actual scientific execution and effect claims remain outside this review. No driver or production-source edits, builds, or additional native experiments were made during this review.

## Exact reviewed sources

- `research156.py`: SHA256 `b17023a05b3360d7329dfc46efdfcaffaae106555005616e37c3a47a8e0e68ba`.
- `prepare_science156.py`: SHA256 `71d2bf8d66ab9f3cb9d83c2b569a525e4da0df209e025a7cd7cfc505e33f5ebe`.
- Native `state152.rs`: SHA256 `c981f1c40fa1ffce78dc4f67999da412be4e4da78da29e0c683419aad775a0a0`.
- Related reads: `gate156.py` artifact, acquisition and training paths; `restore_agent/restore_probe156.py` binding probe; inherited `learning152.Native.request` on the actual worktree.

The main driver was reviewed for bind/open/search state, preflight/terminal branches, model paths, generation/calibration/plan guards, teacher/fit/cost/game callers, and process accounting. This is a source audit, not an assertion that the current scientific outputs exist or passed.

## Verified design correspondence

1. The client caches exact model identity and gate source SHA at successful binding. Model/gate path or scope changes trigger a new binding. A same-path filesystem overwrite does not implicitly replace an already bound snapshot; explicit rebind is the intended operation. Frozen model and gate inputs are separately hash-pinned. Model epoch callers use distinct paths.
2. Successful rebind resets the client binding-local trace and event index while preserving the general successful-query ordinal. Terminal requests do not read missing model/gate source paths and use the native skip branch.
3. Trace queries consume the old two-component trace. Only successful active trace queries advance the event index. Blind queries pass zero trace inputs to the neural gate while maintaining and paying the same actual state update. Static and bare queries retain trace state without committing an update.
4. Each game owns two native processes, one per player. Both states receive each move, then are compared. Each player's model and controller remain in that player's process across opponent turns. This preserves binding lifetime, per-player query clock and memory. Game timeout/error results do not receive a fabricated outcome; nonzero process exit is passed through inherited invalidation.
5. Cost cells create and close their native process within the outer client timer. Their full CPU value is native process lifetime CPU plus client CPU, once. Bind events are retained separately. Native search stopping time, final-operation acquisition target, and full-cell lifetime are distinct scopes; the code does not sum these nested clocks as if independent.
6. Acquisition uses forced temporal bypass versus forced temporal memory with matching logical instructions, state keys, seeds, contexts and ordinal. The code preserves both observed feature vectors and their discrepancy. It explicitly does not claim identical timing traces or a pointwise causal counterfactual from independent timed runs.
7. The gate target is the difference in final native-operation CPU. It excludes subsequent JSON and full process lifetime, which are separately retained. An acquisition target gain alone therefore cannot establish whole-cost improvement.
8. G/T/B gates have 113 trainable parameters each. T/B share the 14-to-7-to-1 architecture and initial seed, while B zeros its two trace inputs. The fitter captures all original backward tensors before every one of 512 optimizer updates, saves exact arrays and validates round-trip bytes. This source path does not yet establish that a particular run emitted the archive.
9. Student training uses the same initialization within seed across labels and 48 updates. D/P/Q share G's teacher data by design. Epoch validation changes the actual evaluator file and checks root evaluation and zero stale hits. Source reuse requires plan, teacher, initialization and final-model hashes.
10. Panel roots are generated through native rule operations without search; accepted roots are nonterminal and rejected on full/feature/semantic overlap with the available prior panels and all already accepted roots. The conclusion is scoped to those encoded keys and those panels, not all reachable game states.

## Findings and boundaries

### Conditional preparation-resume provenance defect

At the reviewed preparation-source SHA, `execute()` reuses an existing successful receipt after checking only command equality, successful return code and log SHA. It does not compare source, executable or dependency/input identities. If code or inputs change between attempts, a prior successful probe can be reused under the new preparation source. The analogous internal panel/calibration resume paths also require their stated identities to remain fixed.

This is not evidence of a stale receipt in the current run. It becomes blocking if code/input mutation is followed by resume without invalidating or versioning the affected successful stage. The parent was informed before C06 and stated that preparation source/input identity will be fixed before execution, with failed attempts preserved. The correction's new source and execution must be assessed under their own identities; this document reviews the earlier SHA only.

### Unused legacy forced-arm API inconsistency

`Native.search` recognizes `cpu_gate_bypass155` and `cpu_gate_memory155`, but default `gate_path156` accepts only `cpu_gate155` among the legacy gate arms. Calling one of those two without an explicit gate path reaches an assertion. The frozen binding factorial uses `cpu_gate155` and acquisition uses the 156 forced temporal arms, so this is not on the reviewed campaign path. Do not advertise those default legacy forced-arm calls as supported until normalized or tested. No production edit was made for this unused path.

### Floating-point oracle scope

The client recurrence writes the second term as `(1-lambda)*zi*zj`, while native computes `(1-lambda)*(zi*zj)`. Their algebraic identity is exact over reals but association may differ in floating point. The client compares with a tolerance of `2e-15`; the independent native release verifier uses the native ordering and obtained zero trace error on its executed fixtures. The client assertion is a tolerance check, not a claim of byte-identical recurrence arithmetic.

### Restore-probe evidence flag

The initial restore binding-probe draft conditionally skipped a successor trace check if the move was terminal, while returning `ordinary_step_preserves_trace=True` unconditionally. The peer corrected it to start at empty tic-tac-toe and assert a nonterminal successor before the mandatory active trace query, with an executed-check count. The corrected source was read back at SHA256 `e40469562a260c0730408e6624f1bcc67ca61147e35e8bcab8f51a3dce77ede8`; the skipped-check reporting issue is resolved in that source. Its wire fields and failed-request counting match native/inherited client behavior. Actual restore execution is still the parent's separate task.

## Existing native evidence, not rerun here

The frozen release is SHA256 `2c7ab094852e6044e72aeb8c86767e37d8f162b63de5d96a3f7323bc93a7e50e` (24,940,520 bytes). The final exact-source focused suites report 21 state tests plus 29 memory tests passed. The actual CLI verifier reports 10 queries, zero feature/trace error, gate-score maximum absolute difference `1.734723475976807e-17` ms and status `implementation_verified`. These establish the tested mechanism and wire scope. They are not statistical performance observations or evidence of a completed Origin156 campaign.

The native OPS output directory has no remaining writers. The parent owns checkpoint/publication and verification-copy operations. All subsequent independent work is read-only review unless separately assigned.
