# Origin155 neural-fitting contract — pre-implementation design

Status: read-only source inspection and design. No Origin155 fit, scientific
implementation, or test execution has occurred in this task. Implementation
requires the root agent's explicit R10 freeze. This note does not change the
frozen research plan.

## Authority and interfaces

The parent is Origin154 commit
`25db97642444e38c74facf7eca6fa0ad120a681f`. The inspected inherited
`learning152.py` has SHA-256
`44d01d3ba8fe6c71240c8c6f033cf2bacdc50b1c11a306ab59665fe375e12c47`.
Origin155's root-owned `research155.py` owns data preparation, `loss_parts`,
`measure`, `L`, the panel, seeds, final model publication, held-out measures,
native inference, and experiment receipts. This task owns only `fit155.py`
and `test_fit155.py` after the freeze.

The proposed public signature is exactly:

```python
actual_fit(net, data, gaps, mode, artifact_dir)
```

`mode` is one of `F`, `M`, `G`, `D`, `P`. A lazy import of `research155` inside
the public function supplies `L`, `loss_parts`, and `measure`; it avoids
duplicating the research loss or creating a module-import cycle. Root-owned
code passes an unused directory for one fit. An existing nonempty fit directory
is retained and rejected rather than silently overwritten. Resumption and
campaign-level provenance remain root-owned.

The planned panel is 23 lanes × 2 seeds × 5 modes = 230 actual fits. Every fit
performs 48 full-network SGD updates with learning rate 0.08, momentum zero,
and no weight decay. F/M/G use ordinary CE + value MSE. D uses ordinary CE +
value MSE + 0.25 hinge. P uses G-teacher data and performs an ordinary base
update followed by a guarded policy-head correction. Every subsequent P
ordinary update starts from that P fit's actual current weights. An independent
G trajectory is a reported comparison, not a per-step safety comparator.

## Inspected model and data semantics

The inherited CPU Torch runtime is 2.11.0+cpu with one intra-op and inter-op
thread. `SmallNet` is Linear(256,32), ReLU, a policy Linear(32,actions), and a
value Linear(32,1) followed by tanh. Parameter order is:

| Name | Shape | Storage |
|---|---|---|
| `hidden.weight` | (32,256) | float32 |
| `hidden.bias` | (32,) | float32 |
| `policy.weight` | (actions,32) | float32 |
| `policy.bias` | (actions,) | float32 |
| `value.weight` | (1,32) | float32 |
| `value.bias` | (1,) | float32 |

Only the two policy tensors are eligible for P's correction. Hidden and value
parameter bytes must remain equal to the just-computed ordinary-step baseline.
The serialization is the inherited `QZ139MLP` header plus six ordered
little-endian float32 arrays. The existing writer checks a load/serialize
roundtrip before accepting a final model.

`data` is `(x, mask, policy, value)`. The teacher builder accumulates typed-action
mass at policy classes. Its normalization check permits an absolute error of
2e-5, so stored target row sums need not equal one exactly. All analytic guard
quantities use the exact stored float32 target values converted to float64;
there is no separate guard-only target normalization. Report the maximum and
mean absolute row-mass error. The nonnegative row mass is
`s = policy.double().sum(1)`.

`gaps['gap']` is stored float32. `gaps['best']` is the independent Boolean set
computed from original reference values. It must not be reconstructed from
rounded gaps. The loss requires exact equality of data and gap legal masks.
The existing loss uses the finite sentinel -1e9 for illegal logits; theory
R06/R07 states the ideal legal-support formula, while acceptance is always
measured with this unchanged computational loss. Any sentinel domination or
nonfinite analytic quantity is a rejected P attempt, never a reason to alter
the root loss.

## P correction and conditional claim

After ordinary base SGD, snapshot all parameter bytes as theta_B. Freeze the
hidden representation and value head. Compute policy-head gradients g_B of the
actual base loss and g_H of the actual mean hinge at theta_B. Capture both
before constructing the direction. With the proposed frozen gamma = 0.05,

```
beta = max(0, gamma - dot(g_B,g_H) / dot(g_B,g_B))
d = -g_H - beta*g_B
```

A zero or nonfinite base-gradient norm, nonfinite projection scalar, direction,
or logit-path quantity causes fallback. Direction construction is not itself a
finite-step guarantee. Independently form the affine policy path with frozen
features, its legal logit slopes u, and actual stored targets. The directional
CE slope and curvature bound are

```
a = mean(s * E_softmax(z)[u] - sum(policy*u))
Ldir = mean(s * (max_legal(u)-min_legal(u))**2 / 4)
```

R06's stored-target-mass corollary gives this formula for arbitrary nonnegative
stored row masses. A zero-mass row contributes zero CE and curvature. An
Ldir = 0 common-logit shift has zero exact CE slope; it cannot provide the
required strict improvement. Finite arithmetic cannot convert that degenerate
case into an accepted certificate.

For each row, the hinge is the difference of two max envelopes with upper
intercepts `gap+z` and best intercepts `z[best]`. At an exact tie the right
envelope derivative is the greatest direction entry among active maximizers.
The mean hinge right derivative is b. Tau is the first positive crossing event
of either envelope over all rows. It need not be a visible hinge kink, since
two envelope switches can cancel. Empty crossing sets give infinite tau;
underflowed/nonpositive events or nonfinite intermediates cause fallback.

The proposed deterministic step is

```
t = min(0.08, 0.9*tau, -a/Ldir)
```

with an absent tau cap when no event exists. Require finite a < 0, b < 0,
finite Ldir > 0, and finite t > 0. This is the sigma = 0.5 CE bound intersected
with a strict fraction of the hinge affine segment. It certifies ideal
real-arithmetic descent only under R06/R07's fixed-batch affine assumptions.
Actual float32 casting, matrix arithmetic, the finite masking sentinel, and
serialization are checked separately.

Construct the candidate policy head in float64 and cast it to float32. Check
that all non-policy parameter bytes equal theta_B. Serialize and reload through
the inherited format, preserving Torch RNG around the loader's construction of
a temporary network. Check byte identity of the roundtrip. Evaluate the same
root-owned loss on the reloaded candidate and the same training batch. Accept
only finite actual base <= base(theta_B) and actual hinge <= hinge(theta_B),
with unchanged value MSE. There is no loss tolerance that permits observed
increase. If an analytic or observed condition fails, restore every theta_B
parameter byte and check equality. Record any zero-byte-change candidate
separately; it is not a strict empirical improvement.

No calibration or test row enters direction selection, step size, acceptance,
or fallback. The safety statement is local to theta_B and the current training
batch. It does not imply a final P-vs-G loss order, held-out improvement,
generalization, game strength, or reduced all-in CPU.

## Original gradient and acceptance artifacts

Before each ordinary optimizer update, copy each actual named float32 gradient
without conversion. This records original execution, unlike the separately
identified post-hoc Origin154 reconstruction. All 230 fits must save the six
named tensors for all 48 steps: 66,240 primary named step tensors. P also saves
the two policy-head g_B tensors, two g_H tensors, and two float64 direction
tensors for each attempted step. Their own step index arrays distinguish
completed capture from failure prefixes.

Use compressed lossless NPZ with pickle disabled. Preserve parameter names,
step order, shape, dtype, C-contiguous raw-byte SHA-256, and an embedded UTF-8
JSON manifest. The manifest identifies the mode, actual counts, input tensor
hashes, source identities, initial model bytes, original-execution provenance,
and capture point. An external receipt binds the final NPZ SHA-256 and size;
an archive cannot contain its own hash. Read the written archive back and
verify every named tensor/hash before declaring artifact completion.

The P ledger records each step's baseline/candidate model hashes, g_B norm,
g_H norm, their inner product, beta, a, b, Ldir, tau, step size, actual before/
after losses, non-policy byte equality, serialization equality, decision,
fallback reason, and effective parameter-change count. Represent absent or
unbounded quantities explicitly in strict JSON rather than NaN or Infinity.

On failure, retain the captured prefix, partial step ledger, failure class,
and actual current model identity before raising. A directory or artifact
write failure must not be presented as a completed 48-step fit. Normal
completion returns the familiar 154 training fields plus archive identity,
actual primary/extra backward counts, manual accepted correction count,
acceptance summary, normalization diagnostics, and source/input provenance.

## Space and accounting

The 23 actual parent model records in
`audit_agent/PARENT_MODEL_PROVENANCE155.json` sum to 2,440,400 parameter bytes,
excluding their 20-byte headers. Hence the uncompressed original-gradient
payload is exactly 1,171,392,000 bytes for 230 × 48 steps. P's two float32
policy gradients plus float64 direction add at most 645,410,304 bytes, for a
combined 1,816,802,304 bytes before NPZ compression and small manifests. The
largest ordinary-gradient fit is 31,187,136 bytes. A compressed estimate such
as 333MB is not the raw upper bound. Sparse legal-action heads may compress
well, but no original tensor will be dropped to satisfy an assumed ratio.

At most one fit's arrays need reside in memory. Archive writes and readback,
candidate serialization, analytic feature/path work, extra autograd calls,
monitoring, and failed attempts all contribute to measured fit costs. Report
48 primary optimizer updates independently of accepted manual corrections.
P can require two additional head-gradient calls per ordinary update; record
actual calls rather than relabeling it as only 48 backward passes. Distinguish
ordinary-update forward rows, guard-evaluation rows, monitoring rows, and
hidden-feature work. Root's external process lifetime remains the all-in
campaign CPU authority.

## Meaningful verification after R10

1. Compare ordinary F/M/G/D training against the root's unmodified loss and
   48-update SGD protocol from identical small-model bytes; verify full
   parameter and original-gradient identities, not only matching scalar loss.
2. Check a finite toy policy path with unequal stored target mass, tied max
   envelopes, no-event case, zero base gradient, and a genuinely descending
   joint direction. Compare derivatives/segment values against independently
   evaluated formula values.
3. Force a rejected P candidate and verify every fallback parameter byte;
   verify accepted candidates satisfy actual serialized float32 train losses,
   hidden/value invariance, and RNG preservation.
4. Verify NPZ name/shape/step/raw-byte fidelity and corruption rejection, plus
   preservation of a deliberately interrupted fit's captured prefix.
5. Independently review the implementation with the proof agent before the
   full campaign. Passing finite tests does not upgrade the exact-real
   conditional theorem into a floating-point enclosure theorem.

This note is ready for root review and incorporation into the R10 frozen
contract. No scientific code has been written by this task at this stage.
