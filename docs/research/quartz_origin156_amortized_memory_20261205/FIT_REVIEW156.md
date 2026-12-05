# Origin156 independent fit implementation review

Reviewer: `/root/theory156`. Date: 2026-12-05. Parent scientific input: `33dab1ff1a06b162fdb64c5401159fb22ff58026`. Frozen mathematical specification: `THEORY156.md`, SHA-256 `ca21f4eff83ab417507be0bce03acee308fad4476433c668d8c906b15ea673d6`.

**Decision:** no implementation-blocking defect was found in the examined `fit156.py` revision. Its Q path implements the L3 generalized finite-mask pullback and the conditional L7 snapshot substitution while retaining the post-base comparator, serialized candidate checks and rollback. The P algorithmic path is preserved. One low-severity evidence-label issue in the test suite should be corrected before claiming raw-byte equality of all cached/full-forward outputs. The root's final `research156` API integration run remains pending by design.

This is an independent source review and verification-receipt inspection. The reviewer did not rerun Torch, modify the owned fit/test code, perform a campaign fit, or mutate Git/remote production state. The reported 19 passing cases are the implementer's actual recorded execution, whose local receipt/log and source identities were inspected; they are not reclassified as an independent execution by this reviewer.

## 1. Reviewed identities

| Input | SHA-256 |
|---|---|
| `learning_agent/fit156.py` | `96e5ae8d31ff58cb54f10fd561d6c7edfd4d6d9b8bd50620df4010eda064b2b3` |
| `learning_agent/test_fit156.py` | `3364c79f246178189d824d9c074d5a5ae5433ace5c0a1814c195a5b035145933` |
| `learning_agent/fit_test_api156.py` | `181a31185849e8216324333fa746f7c74c26fc1f8260ab0606f10753729142a9` |
| `learning_agent/FIT_VERIFICATION156.json` | `1eb7563357b380b0aecb19f81f251cad5246d55d00fcc16c721810551592fcfe` |
| `learning_agent/verification/green01/receipt.json` | `fdb9bd0e7c0bd800cdaa5c120babcc003fd960e6a423b061b765cb6c444fa37d` |
| `learning_agent/verification/green01/pytest.log` | `e10dbe4aec15ca100432fe31b8f624537cfc92ee0daccfde9cc4f049b068c452` |
| `learning_agent/verification/RAW_INDEX156.json` | `d479433be78f2bf251d2c8a20da68b70dc53b82f1b768c0c9f661a10085d9ed1` |
| Parent `origin155_build/learning_agent/fit155.py` | `ddfc65a11aae1e253113b1ebe353dcb4812ebba9d70737cf5ade0dd2246739de` |

The green receipt pins the same fit/test/fixture hashes before and after execution, records exit 0, and its log digest matches the inspected log reporting `19 passed in 21.07s`. The receipt reports 25,455,394,886 ns elapsed wall time and 4,180,275,000 ns child CPU for verification. These are verification-process costs, not campaign performance measurements. The raw index identifies additional remote fit archives; those remote archives were not all downloaded or independently replayed by this reviewer.

## 2. Concrete finding: cached-output evidence label

**ID FIT156-E1; severity low; evidence scope, not an observed fit/guard error.**

In `test_cached_baseline_and_loaded_candidate_equal_actual_full_forward`, both baseline and loaded-candidate comparisons use `torch.equal(a,b)`, but the observation records `all5parts_byte_equal: True`. `torch.equal` tests tensor size and element equality; it is not a raw-byte comparison and does not even distinguish dtype in general. The official [PyTorch torch.equal documentation](https://docs.pytorch.org/docs/2.15/generated/torch.equal.html), retrieved 2026-12-05, explicitly describes that scope. In particular, a signed-zero byte distinction cannot be excluded by an element-equality assertion alone.

The implemented comparisons support exact tensor-value equality for the four tested shape combinations. They do not, by themselves, establish the stronger observation field's byte-identity wording. No actual cached/full-forward disagreement was reported in the run, and this issue does not undermine the actual serialized-model byte checks in the fit implementation.

**Resolution:** during the already planned integration verification, either rename the observation to exact tensor-value equality, or add shape/dtype and raw contiguous bytes assertions before emitting the existing byte-equality field. Preserve the old source hashes and raw verification records; record the corrected verification as a new run. No change to the Q correction algorithm is requested for this finding.

## 3. `_head_pullbacks`: L3 is implemented on the actual expression

The CE residual uses the actual stored row mass `policy.sum(1, keepdim=True)`, the finite sentinel in `softmax(masked_logits)`, division by the batch size, and a final legal-mask Jacobian. It does not silently normalize targets or replace the sentinel with negative infinity. Both head weight and bias pullbacks use the current cached hidden tensor. `_validate_inputs` enforces CPU float32 tensors, target nonnegativity, zero target outside legal support, compatible nonempty legal/best masks and the expected parameter layout.

The hinge path computes the actual expression in the correct order:

```text
best_selected = logits.masked_fill(~best, sentinel).max(1)
expression = (gap + logits - best_selected.values[:,None]).masked_fill(~mask, sentinel)
hinge_selected = expression.max(1)
```

The two selected indices are then used with both Jacobians. `legal_i/n` is added at the upper index; `-(legal_i*best_j)/n` is added at the best index. This is exactly the generalized selected pullback in L3, including constant-sentinel winning branches. Two `scatter_add_` operations also handle coincident indices correctly. Replacing this with an unconditional `e_i-e_j`, or computing an argmax before the rounded subtraction, would violate the specification; the reviewed code does neither.

The recorded tests explicitly cover the unsupported best-sentinel witness, the float32 tie-order witness, an illegal high logit and an outer sentinel branch. Random masked/non-unit cases cover `(n,actions)=(2,3),(5,17),(16,49)`. The recorded maximum CE discrepancy from autograd is `2.9802322387695312e-08`; recorded hinge discrepancies are zero in those cases. Accordingly the source and metadata correctly label Q's provider `algebraic_before_update`; they do not claim that Q follows P's floating-point trajectory.

## 4. Snapshot and serialized-candidate guard: L7 conditions are present

`_cached_snapshot` computes the hidden ReLU, policy output and tanh value branch once at the current post-base model. It retains no cache across optimizer steps. Its expression matches the retained SmallNet forward structure. The snapshot and ordinary model use the same tensor shapes and CPU float32 parameters; the existing tests compare cached/full outputs for `(n,actions)=(1,2),(3,7),(16,49),(5,362)`.

`_correction_cached` copies all parameter tensors and serializes the post-base baseline before attempting the correction. The proposed update is applied only to a deep-copied policy head. Nonpolicy candidate bytes are checked against the snapshot. `_roundtrip_candidate`, unchanged from the parent, writes the candidate, loads it, restores RNG state around model construction, reserializes it, and requires both the loaded payload and on-disk payload to equal the original bytes.

The Q path adds the necessary loaded-nonpolicy check before using the old hidden/value snapshot. Every loaded hidden/value parameter must have the original raw bytes. Only then does `_cached_guard_parts` evaluate the loaded policy head on the same hidden tensor and call the common `loss_parts_from_outputs` using the same cached value output. Under the retained deterministic SmallNet contract, that is the actual loaded model function at the fixed input. The value-loss equality check is meaningful in conjunction with the explicit loaded value/hidden byte check; copying the old scalar loss without this identity check would not have been sufficient.

The observed guards preserve the parent comparison direction: reject nonfinite observations, an active candidate sentinel, changed value MSE, increased base loss, or increased hinge. Equality is allowed, as in P. Successful candidate parameters are copied to the original net and reserialized; the accepted bytes must equal the roundtripped payload. The logical comparator is the current arm's own `theta_B` immediately after ordinary SGD, not the initial model, another arm, or a heldout score.

The inspected test suite contains an actual oversized-step rejection, a deliberately mutated loaded hidden parameter rejection and a serialization-failure rollback. It also records a 48-step Q case with four accepted corrections and 44 `nonnegative_hinge_right_derivative` rejections. These verify specific mechanisms; they establish neither learning benefit nor cost reduction on the research campaign.

## 5. Primary update, failure handling and gradient provenance

`actual_fit` performs the ordinary forward/backward, records the actual primary tensors, and executes the ordinary SGD update before either P or Q correction. The correction snapshot therefore belongs to the correct post-base comparator. Rejected Q attempts restore that snapshot, retaining the already completed primary SGD update. The `finally` block restores every named parameter on a rejection or exception and compares full serialized bytes against the post-base baseline.

Q records its algebraic base and hinge tensors after actual computation and before candidate mutation. It records the float64 direction only after its computation. A zero base gradient therefore has no fabricated direction stream. If computation fails before producing a head tensor, no nonexistent tensor is added. This respects the new algebraic provider's actual computation order; it is not presented as P's two-autograd-call schedule.

The ledger row is appended before cached loss/gradient/roundtrip work. The fit-level failure path preserves the attempted ledger prefix, current model and original gradient archive where artifact creation succeeds. The source explicitly records an artifact failure if an error also prevents failure-archive creation, rather than reporting a nonexistent successful archive. The existing forced-load-failure test verifies one ordinary update and the actual one-step primary/base/hinge/direction prefixes, plus post-base byte restoration.

## 6. P preservation

The reviewer independently compared ASTs against parent155 and found these seven functions unchanged: `_correction`, `_envelope`, `_finite_mask_inactive`, `_loss_values`, `_roundtrip_candidate`, `_validate_inputs`, and `line_guard`. Adding Q to `GradientCapture` does not change P's stream layout. In `actual_fit`, the primary optimizer sequence and P dispatch remain the same; changes concern API selection, new mode labels, Q dispatch, provider metadata and receipts.

Archive/schema names and comparator wording intentionally identify the new cycle, so archive container bytes are not claimed equal to parent155. The recorded P regression compares final model bytes, acceptance summary, 96 extra autograd calls and every stored gradient-array byte while excluding the changed manifest. This is the appropriate distinction between preserved arithmetic/arrays and changed provenance metadata. No accidental P arithmetic change was found.

## 7. Integration boundary and handoff

The root's then-current builder output contained an unfinished `else12` token; it was reported directly to the parent, who confirmed its correction in the source template and that the whole module was still being assembled. This was not a defect in the reviewed fit module and was not treated as a completed API import test.

The isolated `research156.loss_parts_from_outputs` function was parsed separately and its AST matched the verification fixture function exactly. This supports the intended expression handoff but does not replace the root's planned import and actual-API execution after assembly. The root explicitly retained that integration task. The fit review is complete without inventing an integration success.

Proceed with the planned actual-API verification and campaign under the existing code freeze/publication process. Address FIT156-E1 in the planned verification revision if the stronger byte-identity label is retained. No further abstract gate or new mathematical prerequisite is requested by this review.
