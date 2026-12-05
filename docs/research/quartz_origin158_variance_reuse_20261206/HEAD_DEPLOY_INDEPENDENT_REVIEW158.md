# Origin158 prospective native-head deployment review

Date: 2026-12-06, Asia/Seoul. Independent reviewer: theory158. Owner: root.
Read-only review of the identified producer, controls, frozen contract, relevant
existing engine/export helpers, and complete-command launcher. The reviewer did
not change producer files or run training, model-inference, MCTS, or game trials.

## Verdict and evidence status

**Specification: looks good for source freeze and the declared secondary
experiment. Code correctness: looks good for the inspected paths.** The amended
sources close the observed source-binding gap, and an already-existing external
launcher supplies the whole-command cost layer. No unresolved blocker remains in
this scope. This is a source/design review, not an assertion that the prospective
276 model checks or 6,624 MCTS consumer queries have already executed.

| Reviewed item | SHA-256 |
|---|---|
| `root/head_deploy158.py` | `0491253432316dadcfa2f65b659c624a86acd4c1f513b62dead5f350002d85af` |
| `root/test_head_deploy158.py` | `e8adac50a8c761354dc1868851b3993a3bab4a6b3a334e972c6d1410058f55fb` |
| `root/HEAD_DEPLOY_CONTRACT158.json` | `282135456713bd8cd1a8798e69404864df6e7c8020637132982d8f44d7d54176` |
| `engines/launch158.py` | `56c5061662726e8b8c236e7c10e74b9bf34bef8921790c702f998be6906d243b` |

Paths are relative to `work158/`. Initial producer identity:
`13ccc610f5c1e95a2b0de83e1f0fb7be73309a5b2037185833005598da4e7fc6`.
The contract was reported by root as published prospectively at P01 before
primary outcomes. The producer plan was not yet frozen at review time; the
verdict permits freezing the exact amended sources above.

## Mathematical and consumer correspondence

The native training matrix has one action per row and a final bias column.
For the selected final binary64 matrix `W`, deployment constructs
`W32 = float32(W)` once, rejects nonfinite input and float32 overflow, installs
`W32[:, :-1]` as policy weights and `W32[:, -1]` as bias, and checks exact
reconstruction of those stored bytes. It deep-copies the exact exported initial
network and compares every non-policy parameter's shape, dtype, and byte hash
before/after replacement. Thus the hidden and value parameters are unchanged;
only the policy head is replaced.

This is the concrete fixed-feature-to-model consumer bridge. It does not turn the
fixed-feature binary64 bounds into a full-network theorem. The planned native
inference check uses one calibration root for each deployed model and the
existing `2e-5` policy/value tolerance; successful finite checks would not certify
all-state native/Python equivalence. The per-model maximum weight-rounding error
is retained independently of the native inference discrepancy.

The selected arms are prospectively `cv_adaptive1` and `uniform4`, using window0
under both fixed96 and CPU-limited training. For each lane/seed/resource pair,
the model order is determined without outcomes. Both models use the same
arm-independent search seed and the existing `cpu_fresh156` consumer with
nominal16 calibrated CPU and logical/physical caps4096. All three calls are paid;
horizon3 is selected prospectively. Repeated horizons are not independent trials.

The root quantity is computed using the exact native-action pair
`(move_id, policy_idx)` in an existing named512 reference. Distinct native moves
that share a policy coordinate remain distinct. The reference's unvisited-action
fill and alias floor are retained. The observation is
`qstar - qhat(chosen_action)`, and paired gain is baseline regret minus candidate
regret. It is a reference proxy with no asserted true-value error bound. The
existing 184 references are shared; the bridge creates no new independent
reference evidence.

The producer preserves all pairs, byte-identical deployed-model null controls,
and nonnull pairs separately. Model-byte identity is checked after float32
projection, so two distinct binary64 training outputs that serialize to the same
native model are correctly null. CPU-stop fluctuations between such models do
not become student-improvement evidence. Resource modes are kept separate;
nonalias scheduling credit additionally requires six-family coverage. Aggregates
average roots within the observed seed, seeds within lane, lanes within family,
then families; after null exclusion this is a conditional nonnull panel.

## Findings and closure

1. **Source-binding defect, closed.** Initially `summarize()` read deployment
   receipts by path without checking their recorded identities or binding a valid
   receipt to the actual observed root model/cell. The amended source verifies
   both receipt hashes/byte counts before reading, checks lane/family/seed/mode/
   arm/model through `bind_deployment`, requires window0, and requires the paired
   initial-model identities to match. `verify_model` also links the immutable
   head receipt, exported metadata, initial model, and the native input ID to the
   exported NPZ SHA. A separately valid receipt from another model or cell cannot
   substitute for the observation's source.

2. **Whole-command accounting clarification, closed by the existing outer
   layer and new plan binding.** The producer's preparation/lane clocks omit some
   imports, guards, reads, and final serialization. They therefore cannot alone
   represent the full cost. Root identified the existing `launch158.py`; its
   source was independently read at the SHA above. It measures the complete
   child-command lifetime with `os.wait4`, including waited descendants, then
   adds launcher self CPU once. Import/setup, output capture, compression and
   verification are covered; the final small cost-receipt write/print is explicitly
   excluded. The amended deployment plan binds this launcher plus all three
   immutable argv files, and `guard()` verifies those identities. Inner
   preparation, lane, model, and query timers are descriptive and must not be
   added to the complete-command total. Actual command receipts remain required
   as execution evidence, and any failed or repeated invocation remains paid.

## Control evidence

Root reported actual execution of **seven semantic controls, all passing** after
the amendment. The reviewer read all seven controls and did not rerun the same
suite. Their scopes are binary64-to-binary32 rounding/bias layout; invalid and
nonfinite representation rejection; typed-action aliases; invalid reference
regret; family hierarchy and null coverage; seed-vs-root weighting; and rejection
of valid but unrelated deployment receipts. The new last control varies lane,
seed, mode, arm, window, and model identity independently. These controls contain
no scientific performance outcomes.

## Handoff and limits

Freeze the exact amended producer/control identities through the existing
prospective plan, then run the already-authorized workloads through the bound
launcher. Preserve the resulting model/inference records, full root artifacts,
shared-reference identities, and whole-command cost receipts. The downstream
harness extension must bind this schema to its own distinct resource contexts
and direct R03 consumer, preserve typed nulls, and avoid counting shared
references as new independent data.

Actual inference/search completion and the extension's materialization are
separate evidence states. No terminal-strength improvement, full-network
convergence guarantee, outward floating-point certificate, or original P2
promotion follows from this source review.
