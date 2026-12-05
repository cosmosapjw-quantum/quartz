# Origin157 independent P/PC/Q cost repetition

The original 414 fits completed. An external-adapter self-check overlapped their
primary timing window. This is an execution-cost deviation; it is not an
algorithm failure and does not alter the original gradients, training results, or
model files. Their original timings remain available as diagnostics.

`retime157.py` repeats exactly P, PC, and Q for all 23 lanes and three seeds:
207 actual fits, each with the same 48 SGD updates. It loads the original
serialized initialization and reconstructs the same raw G-teacher targets and
training-reference gap tensors. The original frozen `fit157.actual_fit` and
`research157` API perform the training. No training producer is edited, no new
model is selected, and no held-out objective is used.

Six P/PC/Q permutations cycle across the 69 lane–seed blocks in their fixed lane
and seed order. Each block therefore contains all three labels in a declared
order; each permutation occurs either 11 or 12 times. A zero-update optimizer
construction triggers its lazy import before the first measured fit. It does
not produce any training credit and remains part of whole-process setup cost.

The repetition uses one worker. Its coordinator measures the worker's complete
lifetime with `wait4`, including user/system CPU and peak RSS, and measures its
own process CPU and elapsed wall time. The all-in cost includes input loading,
imports, preparation, fitting, gradient compression, byte comparisons, and
receipt writing before the final cost receipt. Individual `train_cpu_ns` and
`train_wall_ns` retain precisely the original fit's measurement scope, including
its gradient archive and local receipt. These costs are nested views and must
not be added together.

For every completed fit, the new final model must equal the original model byte
for byte. Both gradient archives undergo the original full manifest/readback
verifier. Their entire manifests, array names, shapes, dtypes, and uncompressed
array bytes must match. The archive-container byte equality is also reported
separately. Every acceptance/rollback ledger row must match after removing only
the row's CPU timing field, and execution branch counters must match exactly.
Any discrepancy terminates the repetition and preserves the actual completed
prefix and failure receipt. A partial window is not silently resumed or combined
with another timing window.

The independent outputs are under `RUN/retiming157`. `PLAN157.json` fixes all
inputs and 207 jobs. `cells/<lane>/<seed>/<label>.json` contains the actual fit,
comparison, and cost record. `WORKER157.log` retains the execution trace;
`WORKER_SUMMARY157.json`, `RUN_COST157.json`, and `SUMMARY157.json` are immutable
completion artifacts. The final summary uses schema
`origin157_retiming_summary/v1`, exposes one row per fit, and includes a
`whole_process` receipt. The original fit/teacher/model/gradient files are only
read. The cost analysis should use the paired repeated P/PC/Q timings and retain
the first-window costs explicitly as diagnostics.

The actual repetition begins only after the coordinator declares the next
isolated cost window ready. No execution or equivalence result is claimed from
this implementation document alone.
