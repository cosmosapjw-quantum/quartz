# Origin158 engine implementation map

Prospective source design, 2026-12-06 Asia/Seoul. No scientific execution has occurred. Parent owns release, stage records, commits, backup and publication. Engine work begins only after explicit R10 completion.

## Files owned by this worker

- `research158.py`: corrected-binary consumer binding, fresh panel/calibration, normalized target tensors, teacher generation, mixture freeze, full-network orchestration, head input export, root diagnostics, native games, CLI.
- `fit158.py`: ordinary full-network48-step SGD and complete compressed original-gradient archives for F/M/J. No P/Q/cached-head correction arms; their lineage stays in parent theory rather than silently changing this comparison.
- `engine_io158.py`: lossless deterministic gzip records, raw/compressed identities, whole-process CPU budget monitor, compact complete protocol sealing.
- `external158.py`: private immutable external152 modules; current F/J final48 models and corrected158 Native consumer; all8 routes/19pairs; typed whole-CPU/wall censoring; compressed evidence and resume.

Parent owns `common158.py`, theory/contract release, MathHarness and the Rust fixed-feature stochastic trainer and driver. The shared engine experiment contract is bound before scientific outcomes. No producer file changes after its input freeze without explicit new attempt identity.

Focused C-loop acceptance addresses concrete new seams: actual corrected child executable identity; duplicate typed-action alias aggregation and common mask support; nonunit stored target gradient linearity/residual; safe-alpha endpoint/zero-denominator/F-fallback controls; gzip independent readback and completed-cell resume; whole-CPU censor kept unscored; 23lane/19route-pair coverage and contrast-specific alias handling. Reuse already source-bound Go/async and external process-clock controls rather than rerunning unrelated old tests.

## Corrected native launch

Load inherited156 context through `consolidation_runtime156.load_context(ROOT158,DATA,RUN158/inherited_context)`, allowing its frozen-data/source guard to validate original provenance. Then replace the returned module's `BINARY` with the independently identified corrected binary, and bind the new driver's BINARY to that same path. The actual `research156.Native.__init__` passes module-global BINARY to learning152.Native; an unrelated wrapper BINARY is insufficient. Probe the resulting actual child executable and model-bound query after coding release.

Every CPU query explicitly sets logical/physical safety limits4096. Fixed-logical queries retain their declared32/128/512 logical limits. Nominal N means measured fresh32 calibration CPU multiplied byN/32; it is neither seconds nor a promise of exactlyN evaluator calls. All model bind/startup/query and whole invocation CPU remain separately observable and non-additive.

## Evidence compression

Native protocol source is retained unchanged. Close a Native process, then seal its complete log into deterministic gzip with mtime0 and an independent uncompressed SHA/readback. Remove the expanded file only after successful equality verification; failures retain their prefixes. New large game/teacher records can write gzip directly. External152's `run_one` reads its final raw game file to return a digest, so its adapter seals that file only after `run_one` returns, before the next cell. Resume and summary find either a completed raw record or its sealed gzip, never rerun a completed cell due only to compression.

Small source/plan/calibration/fit receipts and model binaries keep their native formats. Gradients and head arrays use lossless compressed NPZ with unpickled array manifests. Backup must run only after all active writers close.

Every CLI phase emits an outer invocation receipt after cleanup, artifact writing, gzip/readback and child waiting. Runner CPU plus RUSAGE_CHILDREN is the paid cost boundary, including worker/native descendants. Nested teacher/fit/game/query clocks remain diagnostics and are never summed again on top of the outer phase. The final small cost-receipt write itself is explicitly outside that measured boundary.

## Whole-game budget monitor

The monitor starts immediately before the game invocation. Whole CPU is current runner process delta plus reaped-child RUSAGE delta plus current whole-thread-group CPU of live child processes launched by this game. Native games track both native children; external games also track the active immutable helper's LIVE_LINES. Do not infer whole-process CPU from surviving-thread schedstat alone. Check before each next decision, keep last before/after values and completed-query overrun, and type a CPU cap separately from a wall deadline.

Native and external caps are10s whole CPU/60s wall, with fixed family ply caps. A query already begun before the cap may finish and its overrun is retained. Clean terminal results produced by that completed quantum retain their terminal authority. Timeout/crash/rule mismatch/cycle-void/censor stay null WDL. Closing and evidence serialization costs remain in full paid invocation accounting, distinct from the decision-loop stopping monitor.

## Ordering and export API

1. Corrected-consumer probe and focused implementation controls.
2. Generate/validate1,150 fresh roots and calibrate measured fresh32 CPU.
3. Freeze all producer/input identities, then generate2,944 teacher/reference rows across23lanes.
4. Compute all23 calibration-only shared three-seed J coefficients; freeze a complete mixture manifest before any training/test metric.
5. `export_head_inputs(lane)` creates all69 immutable initial-feature bundles.
6. Run207 full-network fits at fixed48 steps, verify native serialized inference, then heldout/root/game protocols.
7. Parent consumes head bundles for the separately declared Rust stochastic experiment and controls serial timing windows.

Head input path: `RUN158/learning158/head_inputs/<lane>/<seed>/input.npz`; sidecar `meta.json`. Keys: `H_train`, `H_calibration`, `H_test`, `Q_train`, `Q_calibration`, `Q_test`, `mask_train`, `mask_calibration`, `mask_test`, `mass_train`, `mass_calibration`, `mass_test`, `W0`. H has33 columns with unit bias; W0 is A×33; Q/mass/H/W are little-endian float64 formed from exact storedfloat32 quantities; masks are bool. Metadata include every array identity and root/model/teacher/mixture/plan/source/binary identity.

The initial feature map is `ReLU(initial.hidden(x_float32))` evaluated by the actual initial network, then converted to float64. This preserves the exact chosen feature snapshot; the independent native head experiment uses float64 matrix arithmetic and must record that it need not bit-match a later full-network float32 forward pass.
