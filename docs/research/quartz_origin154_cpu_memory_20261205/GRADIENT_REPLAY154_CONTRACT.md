# Origin154 gradient artifact reconstruction

## Status and purpose

The original 184 student fits saved their step objectives, gradient L2 norms,
backward/update counts, measured curves, initial models, and final models. They
did **not** save full gradient tensors contemporaneously, despite the frozen
`NUMERICS154.md` requirement. This recovery does not alter that historical fact.

The new `gradient_replay154.py` re-executes the frozen mathematical update from
the stored initial model and actual stored teachers/references. Its outputs are
post hoc reconstructed tensors. Exact agreement with all retained original
scalars and final model bytes establishes reconstruction consistency. Since the
original full tensors were never recorded, a direct byte comparison against
those original transient tensors is impossible. The recovery is not an
additional independent fit, new training sample, or performance result.

## Immutable scope

The primary plan SHA-256 is
`4fb60f8a5ca5298233ba8d9627fb818c9f6c9470c9a5e7735673eedaf133ab44`.
The plan pins the primary driver, inherited model/tensor helper, training panel,
and numerical definitions. The recovery checks those identities before fitting
and rechecks them after completion; the current common module is also hashed.
Each recovered fit binds the exact original fit receipt, init/final model, and
teacher file hashes. Original models, receipts, teachers, and frozen sources
are read-only. The original final model is not regenerated or replaced.

The fixed scope is 23 lanes, seeds 1545101 and 1545103, labels F/M/G/D: 184
reconstructions. Each performs the original 48 SGD updates, learning rate 0.08,
with lambda 0.25 for D and 0 for other labels. D uses the actual stored G
teacher targets and original stored reference gaps. The exact frozen panel
order and existing loss/measurement functions are reused. CPU Torch 2.11.0+cpu,
float32 parameters, and one intra/inter-op thread match the original receipts.

## Equality gates and failure retention

At each step, after backward and before the SGD update, all six named parameter
gradient arrays are copied without a dtype conversion. The objective and the
same float64-accumulated gradient L2 computation must equal the corresponding
original JSON values as binary64 numbers, including their bit patterns. A one
ULP discrepancy fails; no tolerance, retuning, target regeneration, or model
selection is allowed. The backward/update count must be one per original step.

After step 48, every retained measured curve must agree, and the little-endian
float32 model serialization must match both the original final SHA-256 and the
actual original model bytes. Primary model/fit bytes are rehashed after each
fit; teacher bytes are rehashed after each lane. A mismatch stops the campaign.
Captured gradient prefixes and the state at failure are retained with a failed
receipt. An incomplete or failed fit directory cannot be silently overwritten.

## Artifact schema and size

Each successful fit writes `RUN/gradient_replay154/<lane>/<seed>/<label>/` with
`gradients.npz` and `receipt.json`. The NPZ is a lossless ZIP/DEFLATE container
with no pickle. Array names preserve parameter identity:
`hidden.weight`, `hidden.bias`, `policy.weight`, `policy.bias`, `value.weight`,
and `value.bias`. Their leading axis is update step 1 through 48; subsequent
axes preserve the original parameter shape. Arrays use little-endian float32
in C order. Embedded UTF-8 JSON records the parameter order, name, shape,
dtype, step order, source/input hashes, per-array raw SHA-256, and explicit
reconstruction provenance. Each archive is read back and checked immediately.
The receipt binds the compressed archive SHA-256 and exact comparison results.

The exact uncompressed gradient payload estimate is **937,113,600 bytes**
(893.7 MiB), across 52,992 named step tensors. The largest fit is 31,187,136
bytes (29.7 MiB). The compression ratio is unmeasured before execution;
storage is budgeted using raw bytes plus small container/metadata overhead.

## Execution and accounting

Use the project `venv/bin/python`. `estimate` reads only source/receipt/model
metadata and starts no Torch training. `run` performs the serial replay and
writes `ESTIMATE154.json` and `SUMMARY154.json` in the recovery output tree.
`verify --archive <path>` validates a stored container independently of fitting.
The unit tests cover float32 byte fidelity including signed zero, corruption
rejection, exact scalar mismatch rejection, and failure-prefix shape.

A separate parent process records the complete child lifetime with `wait4`,
including interpreter startup, tensor preparation, reconstruction, compression,
validation, and serialization. Its campaign receipt stores user/system CPU,
wall duration, peak RSS, exit code, command, environment thread settings,
script hash, log hash, and summary hash. These are recovery costs; they never
replace original fit or search timings. New primary fits and new performance
evidence are both zero. No engine searches or games run during reconstruction.
