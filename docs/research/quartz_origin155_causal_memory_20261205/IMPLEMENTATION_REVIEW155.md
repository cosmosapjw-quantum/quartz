# Independent Origin155 P implementation review

## Review disposition

**Final disposition: the three identified findings are closed against fit source `50bb60d1e7f29f2c3689ad966c5f1812db1934c86eeb66710d3028977d58a3b5`; no remaining P implementation blocker was identified in the reviewed scope.** The initial review found two correction/failure-recording defects and one smaller byte-identity reporting defect. The exact narrow fix was inspected, the original failing regression evidence was retained, and the corrected source's 22-test success log and source-bound receipt were inspected. This releases this review's hold on the frozen P implementation; it is not campaign completion or performance credit.

This reviewer changed no author implementation, root loss, model, experiment, or remote Git state. The independent executions were tiny NumPy formula and byte witnesses, with **zero fits, backward calls, optimizer updates, native searches, or games**. Author-run fitting tests are reported separately from this reviewer's evidence.

The review is against the frozen `FIT155_DESIGN.md`, the exact-real R06/R07 proof, and the actual inherited SmallNet and root loss. It addresses the implementation's local training-batch guarantee; it does not certify held-out performance, the independently evolving G trajectory, game strength, or numerical interval bounds.

## Reviewed source identities

| Item | Initial reviewed SHA256 |
|---|---|
| `learning_agent/fit155.py` | `0d5eff546b763d28a98ab5ca5fef10cef606d5bbe1eb800bfff8629ca1e81a79` |
| `learning_agent/test_fit155.py` | `6d204535c226443c7ce27123f4c2e3ad14f4454eb05bfcaad66dcda5c995c31b` |
| `learning_agent/FIT155_DESIGN.md` | `d00bea1bf596d2efcebf505c50e0e353af594b82f8cbca4a5beeace95cd59751` |
| inherited `learning152.py` | `44d01d3ba8fe6c71240c8c6f033cf2bacdc50b1c11a306ab59665fe375e12c47` |

The original fit source is preserved byte-for-byte in `fit155_reviewed_before_fix.txt`. The entire root research file changed during the review while unrelated integration work continued. A separate function-source comparison confirmed the following three functions are byte-identical to parent154, and binds the reviewed computations independently of unrelated whole-file edits:

| Root function | Exact function-source SHA256 |
|---|---|
| `gap_tensors` | `7db095c36e6f30b2d173004bd73ee69ab2eb0d68e6158828f137f1b0254f7cb4` |
| `loss_parts` | `76be32331817799bf81535a5dac9edb7fb7334a14c45756aa0829db6a9fe5b3f` |
| `measure` | `1ca5c3370a507b206159eb5b1a0f0eddff8e9a442c8c0bdc83778d14e246c064` |

The exact file and function snapshot is recorded in `IMPLEMENTATION_REVIEW_SOURCES155.json`. A campaign must launch fresh interpreters after freezing the source files: start/end file hashes alone cannot establish the identity of an earlier imported, cached module if its file was edited before the fit began.

## Findings requiring closure

### I1 — Loaded-candidate finite-mask invariant was not checked

**Initial status: implementation defect, independently numerically checked.** The original `_correction` checks finite-sentinel suppression and the best-class maximum only at theta_B. It later measures the reloaded candidate's root loss, but does not recheck whether the finite sentinel has replaced the candidate's best-class logit. Actual computational loss nonincrease does not imply that this invariant is preserved.

A three-action, one-row formula witness uses legal classes 0 and 1, best class 0, stored targets `(float32(0.1), float32(0.9), 0)`, and gaps `(0,1,0)`. The baseline legal logits are `(-999999936,-999998976)`. The legal direction `(-512000,-513600)` has a computed negative CE slope and hinge right derivative. The unchanged line guard accepts

\[
a=-160.0000023841858,\quad b=-1600,\quad
L_{\rm dir}=639999.9856948853,\quad
t=0.000250000009313226.
\]

After float32 casting, both legal logits shift by exactly -128. The original root-loss formulas produce:

| Quantity | Baseline | Rounded candidate |
|---|---:|---:|
| Actual float32 CE | 96 | 96 |
| Computational finite-mask hinge | 960 | 896 |
| Exact legal-support hinge on the rounded logits | 961 | 961 |
| True best-class logit | -999999936 | -1000000064 |
| Finite-masked best maximum | -999999936 | -1000000000 |

Thus the candidate meets nonincrease of the two observed losses while its apparent hinge reduction is caused by the sentinel replacing the true best logit. This is a witness for the insufficiency of the acceptance invariants, not a claim that this arbitrary direction was generated in a campaign fit. Different training masks can induce common shifts on a particular root's legal subset, so a legal-subset common shift cannot generally be ruled out from policy-gradient shift invariance over the entire head.

The full independent witness, exact stored targets, and source binding are in `MASK_WITNESS155.json`. Required fix: apply the same finite-mask predicate to the actual reloaded candidate logits and reject a violation while retaining theta_B. The root loss must remain unchanged.

### I2 — Nonfinite rejection records were not strict-JSON-safe

**Initial status: failure-preservation defect, independently byte/scalar checked.** `_loss_values` originally returns raw Python float NaN/infinity. The explicit `nonfinite_observed_candidate_loss` branch stores that dictionary in `row['after']` and returns a fallback row. Both `acceptance.json` and the failure receipt are written with `allow_nan=False`; that retained row therefore makes their serialization fail instead of preserving the intended classified rejection.

The affine-logit drift diagnostic has an adjacent exposure: root loss masks raw illegal logits, so a nonfinite raw illegal logit can coexist with a finite computational loss. Writing the maximum absolute float64-versus-float32 logit discrepancy before verifying its finiteness can place infinity or NaN in the ledger.

The scalar witness calls the original `_loss_values` with a finite base/CE/MSE and infinite hinge, then confirms that strict JSON serialization of the intended rejection row raises `ValueError`. It does not require fitting or backward execution. It is recorded in `LEDGER_WITNESSES155.json`.

Required fix: preserve nonfinite status using an explicit JSON-safe representation such as null together with a classified rejection reason, check baseline/candidate losses before comparisons, and verify raw/affine logit quantities before writing numeric diagnostics. Preserve the already captured gradient streams and the complete theta_B fallback.

### I3 — Numerical parameter equality was used as byte equality

**Initial status: smaller provenance defect, independently byte checked.** The original code chooses `accepted_float32_no_change` from the count of `parameter != snapshot` entries. IEEE float32 positive and negative zero compare numerically equal but have different bytes. The frozen contract specifically distinguishes zero-byte-change candidates.

The independent witness confirms that `(float32(+0) != float32(-0)).sum()` is zero while their byte strings and SHA256 digests differ. Required reporting fix: retain the numerical effective-change count, and separately compare the serialized candidate payload with baseline bytes. The no-byte-change label must use that latter comparison. This finding does not change the loss acceptance rule.

## Conditions closed by source inspection

### Actual stored targets and the CE directional model

Input validation requires nonnegative float32 targets on the exact legal support, without silently renormalizing them. The guard converts the stored values to float64 and uses their actual row sums. Its slope is `mass * dot(softmax(z), u) - dot(target, u)` and its curvature bound is `mass * range_legal(u)^2 / 4`, averaged over roots. This matches the stored-target-mass corollary and the root's literal soft-target CE.

The actual affine path is deliberately built from frozen float32 hidden features and stored head parameters with float64 arithmetic. It is generally not bit-identical to the root's float32 forward logits. The source records their discrepancy and independently evaluates the actual serialized candidate, which is the required separation between the ideal path and the computed model. It must continue to describe the analytic guard as a finite numerical proposal check, not interval arithmetic.

### Fixed masks, independent best-class identity, and tied envelopes

The root's gap and data masks must match. Best classes are taken from the separately stored Boolean `gaps['best']`; they are not reconstructed from rounded gaps. `_envelope` selects the largest direction among exactly tied current maximizers, then takes the first positive crossing from faster inactive lines. Both upper and best envelopes enter the global minimum event time. This implements the derived right derivative, including tied best classes.

`line_guard` traps overflow, invalid arithmetic, and division errors. Nonpositive or nonfinite crossings are rejected. An empty crossing set is represented as an unbounded event using `tau=None` plus an explicit flag. A zero curvature or nonnegative CE/hinge slope is rejected. The step is the frozen `min(0.08, 0.9*tau, -a/Ldir)`. The 0.9 margin is practical numerical room; it is not a directed-rounding proof.

An arbitrary autograd-selected hinge subgradient is used only to propose a parameter direction. The independently computed tied-envelope right derivative must also be negative, which prevents treating the selected subgradient as the true directional derivative at a tie.

### Correct local comparator and parameter path

The ordinary full-network SGD update occurs before `_correction` snapshots theta_B and measures its losses. This is the current P trajectory's local base proposal, not a stale pre-update model or the independently trained G trajectory. The correction modifies only `policy.weight` and `policy.bias`; hidden and value bytes are compared with theta_B before serialization.

The inherited SmallNet has only deterministic Linear/ReLU/Linear/tanh operations and the six declared parameters; it has no dropout or mutable normalization buffers. Recomputing its hidden features therefore satisfies the fixed-feature premise on this inspected model. The optimizer is ordinary SGD with default zero momentum and weight decay, so there is no candidate optimizer state to restore.

### Actual serialized acceptance and RNG

The candidate is constructed in float64, cast into float32 policy tensors, serialized through the inherited format, and reloaded. The roundtrip checks both returned model bytes and on-disk bytes. The inherited loader constructs a temporary randomly initialized SmallNet before copying weights; `_roundtrip_candidate` saves and restores the CPU Torch RNG in a `finally` block, including loader failure.

Acceptance compares the unchanged root loss on the reloaded candidate with the freshly measured local theta_B loss. It permits no observed base-loss or hinge increase and requires exact equality of the observed value MSE. The original network receives the reloaded candidate parameters only after these checks, and its serialized bytes must equal the checked payload. Equality is permitted, so an accepted correction is not automatically a strict observed improvement. This distinction remains necessary even with negative ideal directional slopes.

### Complete fallback and gradient state

Every rejected or exceptional attempt restores all six snapshotted parameter tensors in a `finally` block and verifies the complete serialized baseline bytes. A failed partial candidate copy also takes this path because `accepted` is set only after payload identity is checked. `torch.autograd.grad` supplies the extra head gradients without accumulating them into the ordinary parameter `.grad` buffers; the next ordinary update explicitly clears those buffers. No momentum state is changed by manual candidate proposals.

### Original-gradient and failure-prefix accounting

All six original float32 primary gradients are copied after the actual backward call and before SGD. Extra P base and hinge head gradients are copied before float64 direction construction; the two direction tensors have a separate float64 stream. Each stream has its own successful capture indices. `GradientCapture.add` validates and copies a complete stream entry before appending it, avoiding half-appended parameter groups.

The NPZ preserves names, shapes, dtypes, contiguous raw-byte SHA256s, step arrays, and an embedded strict-JSON manifest. It disables pickle on readback, verifies every declared array, checks the stream lengths, and binds the external archive bytes separately. Both temporary and final archive containers are read back. The provided corruption test changes tensor bytes without changing the manifest and requires rejection.

On training failure the code retains the current model, captured gradient prefixes, successful/attempted call counts, ordinary step receipts, and P ledger prefix before re-raising. A captured backward step can legitimately exist without a successful SGD update, so stream indices and successful update counts must not be conflated. Findings I2 and the requested P-specific failure regression concern whether this intended failure path remains usable in the presence of exceptional candidate diagnostics.

## Focused test evidence and remaining boundaries

The author reported 17 green tests against the root155 API for the initial fit source. The reviewer inspected those tests but did not independently rerun their 48-update fixtures. They cover F/M/G/D identity against independent ordinary SGD, original gradient bytes, actual target mass, ties/events, common-shift rejection, nonfinite line rejection, accepted/rejected P paths, all-parameter fallback, roundtrip RNG, a two-step ordinary failure prefix, and archive corruption.

Two meaningful coverage additions were identified before release: an accepted correction through nonzero hidden features with actual policy-weight changes, and a P serialization/loader failure retaining extra streams and all-parameter fallback. The final source's 22-test run includes both additions alongside three regressions for I1/I2. These tests address specific remaining risks and do not substitute for the independent proof or for campaign outcomes.

The remaining mathematical limitations are unchanged: no interval guarantee for float arithmetic; no guarantee of strict observed decrease when equality is accepted; no final P-versus-G ordering from local comparisons; no generalization or game-strength inference; and no correctness claim for a different model architecture or changing loss/mask contract.

## Final-source closure record

The initial findings above are retained so the original failure modes and their evidence remain auditable. The final rebind covers the exact changed risks, not a new review of unrelated research-driver work.

| Finding | Final status | Closure evidence |
|---|---|---|
| I1: loaded-candidate sentinel | **Closed** | A shared finite-mask predicate now checks finite raw logits, legal suppression, and the best maximum on both theta_B and the actual reloaded candidate. The sentinel regression fails on v1 and passes on the fixed source with full fallback. |
| I2: nonfinite ledger/failure fields | **Closed** | Nonfinite losses become explicit null values and are rejected before gradient/comparison use; nonfinite forward/affine logits and drift are rejected before numeric ledger insertion. Unexpected correction exceptions are classified before the restoring `finally`. Both failure regressions fail on v1 and pass on the fixed source. An independent tiny scalar rerun confirms null encoding and successful strict JSON. |
| I3: numerical versus byte change | **Closed by source/byte reasoning** | `candidate_bytes_equal_baseline` compares actual payload bytes; `accepted_byte_identical` and the byte-change count use that comparison. Numerical effective-change counts remain separate. This small reporting fix does not require another fitting test. |
| Nonzero hidden-feature path | **Closed for the focused fixture** | The final test has four accepted corrections, at most 66 changed parameters per accepted step, nonzero policy-weight directions, unchanged non-policy bytes, and equal value MSE. |
| P loader failure and capture prefix | **Closed for the focused fixture** | The injected loader failure retains one primary update and one entry in each base/hinge/direction stream, restores exact post-base bytes, writes the failure archive, and re-raises. |

The fixed source additionally rejects a nonfinite ordinary objective before backward. It does not change the root loss, direction formula, step formula, 48-update schedule, learning rate, target normalization, or ordinary optimizer. The exact diff is `learning_agent/FIT155_REVIEW_DIFF.patch`, independently compared with this review's original source snapshot.

### Final source binding

| Item | Final SHA256 |
|---|---|
| `learning_agent/fit155.py` | `50bb60d1e7f29f2c3689ad966c5f1812db1934c86eeb66710d3028977d58a3b5` |
| `learning_agent/test_fit155.py` | `60c6d18e88cbe1b5dc27d456cd2485e32619f928b67eba27f878f2cbbd7ba8c5` |
| current `research155.py` | `7a84536aa4adee707717427c73962c0564d990493256343abfe162644251c165` |

Green02 executed against whole research API SHA `c6b329a640c0ee644aa4764047f2bf506e260af3ed7bc6d7cdc5311a4f94ea98`. The subsequent root-driver changes were not covered by that test execution. For this P review, the current root was rebound only after independently confirming that `loss_parts`, `measure`, and `gap_tensors` retain the exact function hashes above and the inherited model helper remains unchanged. The root has stated that campaign phases start in fresh processes after source freezing; this is the procedural condition needed to bind loaded modules to file identities.

### Inspected execution evidence

| Evidence | Observed result | SHA256 |
|---|---|---|
| `verification/red02/receipt.json` | Exit 1 on original fit SHA, same final regression-test source | `16245d6d751587ca8873f9a88d8c92cdb0333b320fd2e18225a20c787c5f3821` |
| `verification/red02/pytest.log` | 3 failures, 19 deselected; sentinel acceptance, strict-JSON error, and unclassified nonfinite raw logit | `2247e2ed9d0e245a2493d96803354edc8a952e39ca160afa4d570b6f8c19ec0a` |
| `verification/green02/receipt.json` | Exit 0; binds fixed fit, final tests, actual root API and command | `b359cbc830086679625ce819d79d1e2325a4c0bd0cb46c1b55f7b4683241553d` |
| `verification/green02/pytest.log` | 22 passed in 2.92 seconds | `a6f921d30f4fdb83310fa40d24ab3ab3add846e17ea9387db32fa6cf5f0fdd6f` |
| `verification/green02/ARCHIVE_READBACK.json` | Author reports 18 verified original-gradient archives and one expected corruption rejection | `28e4d97ccfdeeec0028124745d45ba6cc13ffde8e4843805b5e2ef8a9bdbfe0e` |

The reviewer read and hashed these copied receipts/logs and inspected the corresponding test source. The reviewer did not rerun their fitting fixtures or independently read all remote gradient archives; the archive-readback statement is explicitly the author's recorded verification. The independently executed checks remain the formula, scalar, and byte witnesses in this directory, with no fitting or scientific-campaign credit.

There are no unresolved code findings from this scoped review. The finite-arithmetic and empirical boundaries stated above remain limitations of what is certified, not outstanding defects to be relabeled as solved by the focused tests.
