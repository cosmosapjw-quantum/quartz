# Origin155 completed-fit reconciliation

Status: 14 local focused tests pass; independent scoped module review is closed.
No original fit, research driver, or native source was changed.

## Public contract

input_context(data, gaps) accepts actual R.L.tensors and R.gap_tensors outputs.
It independently hashes x, mask, policy, value, gap, best, gap_mask, floor and
complete canonical proxy JSON. It also computes actual stored-target mass
diagnostics. It imports neither fit155 nor Torch and runs no model.

reconcile_fit(x, gm, acceptance, mode, expected_sources=..., expected_inputs=...,
expected_context=...) takes the completed root fit receipt, the manifest from
a successful verify_archive call, and the complete acceptance JSON object.
It returns a reconciliation receipt or raises ReconciliationError.

expected_sources has exactly fit_module, research_api, and model_helper, each
with path and sha256. Use frozen PLAN fit_driver_sha256, driver_sha256, and
helper_sha256 respectively, plus the corresponding resolved source paths.

expected_context has exactly lane, seed, arm, plan_sha256, teacher_sha256,
initial_sha256, final_sha256, model_path, gradient_archive_path,
gradient_archive_sha256, acceptance_ledger_path, and acceptance_ledger_sha256.
Use independently selected context fields and actual file hashes.

Construct actual F/M/G teacher tensors and common reference gaps once per lane,
in the declared train-root order. Build input_context for each teacher arm.
D and P receive the G teacher input context. Never build expected inputs by
copying gm input identities; their external reconstruction is the point of
this check. Call verify_archive and bind archive/ledger SHA values before
calling reconcile_fit. Keep any failure fatal to that comparison.

The returned object preserves primary_named_step_tensors, raw_array_bytes,
and archive_sha256 for existing aggregates. It additionally records all stream
indices/counts, execution counters, accepted/rejected summaries and input/model
bindings. Record the reconciler source hash beside the analyzer source hash.

## Scope and numerical boundaries

Primary indices are exactly 1..48. P base/hinge streams are paired at steps
whose baseline loss passed. A zero base gradient captures both head gradients
but no direction. Finite non-null beta causes direction capture, including a
rejected nonfinite direction. Gradient-payload finiteness is not imposed by
this metadata checker.

Extra backward calls, hidden-feature rows, guard forward rows, roundtrips,
model serializations and manual byte/numeric changes are derived from the
ledger and compared with per-step, manifest and wrapper counts. Missing zero
counters are allowed; unknown or inconsistent counters are rejected.

Accepted entries must satisfy the frozen analytic rule, actual local loss
nonincrease, unchanged value MSE, both mask checks, serialization/non-policy
checks, and final-step linkage to actual final model identity. Rejected
entries must have the appropriate stage/reason and all-parameter byte fallback.

Raw input bytes, arrays, sources, model identities, steps and counts are exact.
Only four finite nonnegative mass diagnostics allow absolute tolerance
8*eps64*(actions+rows+1)*max(1,max_mass), to cover NumPy/Torch float64 reduction
order. No relative tolerance or target normalization is used.

## Verification evidence and remaining caller responsibility

Actual metadata fixtures: tictactoe F/P and chess P at seed1555101, read without
gradient-array decompression. Their schema/count checks pass. These metadata
fixtures use cached input identities and do not themselves establish independent
actual-teacher provenance. Separate NumPy fixtures test independent input,
mask, proxy and mass reconstruction. Root's integrated actual-data caller closes
the remaining provenance check across the full panel.

All tests run locally with unittest. Synthetic tampering and alternate-stage
records are explicitly test fixtures and supply no performance credit.
