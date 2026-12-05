# Origin156 independent analysis/reconciliation review

## Verdict and scope

No blocking defect found in the requested source scopes. The reviewed code keeps original-execution tensor evidence, finite-search proxies, descriptive timings, deterministic missing-outcome bounds and scientific effect claims distinct. This review ran no experiments, no training, no native process and no new tests. It does not certify a scientific result that has not yet been produced.

Exact reviewed sources:

| File | SHA256 |
| --- | --- |
| `analysis_agent/analyze156.py` | `94487d4d27d1956f494fbea693ede82c16cd679cd91d0227a7ab7e4b3ad0f215` |
| `analysis_agent/reconcile_fit156.py` | `3587256cd008750df3fdf3dd1b9f11c74d2d9806d5fa2d89fadbc9de1781bf63` |
| `analysis_agent/test_analysis156.py` | `c26c909c4a7ad40dd84e6382d489445dff76ca3b1711af12fc0ad0e83599df08` |
| Related producer `learning_agent/fit156.py` | `96e5ae8d31ff58cb54f10fd561d6c7edfd4d6d9b8bd50620df4010eda064b2b3` |

The first three files were read in full. The producer was read at the original-gradient capture/fit loop, cached-head pullback, cached snapshot/guard, protected correction and candidate serialization paths relevant to this review. Driver/gate context is separately recorded in `DRIVER_REVIEW156.md`.

## Original student-gradient evidence

The reconciler derives expected tensor identities from the actual ordered teacher/reference rows rather than copying the manifest's identities. It binds lane, seed, arm, plan, teacher, initialization, final model, source files, gradient archive and acceptance ledger. The teacher reader requires the complete planned root/arm coverage and rejects duplicate keys.

For every fit it requires the 48 primary step indices in order, the six named model-parameter tensors with exact shapes/dtypes, the original stream indices and raw-byte hashes, the planned learning rate/objective coefficient, fixed-final-update selection and one-thread contract. `reconcile_arrays` then opens every saved array, checks the actual bytes and recomputes all 48 primary norms. This goes beyond cross-checking receipt hashes alone.

The explicit provenance boundary is correct: the reconciler checks consistency of captured original tensors and an independently supplied context. It neither reconstructs gradients by replaying the declared loss nor proves the honesty of an arbitrary untrusted producer. Original execution is supported by the reviewed capture-before-update code and the eventual source-bound run receipts. A successful synthetic fixture is not an actual fit.

## P/Q correction and call accounting

P's extra provider is `autograd_before_update`; Q's is `algebraic_before_update`. The source increments and records actual head pulls after the current arm's ordinary base SGD update. For 48 finite-baseline corrections, P requires 96 extra head autograd calls and Q requires zero extra autograd calls plus 96 algebraic head pulls. All arms retain 48 full-network primary backward calls. Counts are derived from reached stages, so a declined nonfinite/zero-direction path does not fabricate an absent direction stream.

Raw captured base/hinge head vectors are promoted to float64 for independent norm/dot checks. The reconciler recomputes

\[
\beta=\max\!\left(0,0.05-\frac{\langle g,h\rangle}{\|g\|^2}\right),
\qquad d=-h-\beta g,
\]

with explicit reduction tolerances and raw-array checks. The algebraic source uses the same finite-mask hinge expression and its selected indices, including the general legal/best mask factors. It does not silently replace the finite sentinel by negative infinity.

The Q snapshot is rebuilt at every current post-base state; no hidden tensor is reused across SGD updates. The candidate is serialized and deserialized, loaded nonpolicy bytes must equal the snapshot, and candidate evaluation uses that identical hidden/value snapshot. This is the stated snapshot-substitution scope. It is not a claim that P and Q have bit-identical gradient reductions or identical training trajectories.

Accepted corrections must satisfy the recorded same-batch, same-current-baseline base/hinge nonincrease and exactly unchanged value MSE. The final candidate/baseline hash is tied to the final saved model. Rejections require complete byte restoration and zero effective changes. The analysis labels this as a local comparison with the current arm's own post-base state; it does not relabel it as heldout improvement or dominance over G.

Candidate round trips, serialization/deserialization counts, ordinary/monitoring rows, P's additional hidden/guard forwards and Q's cached hidden/policy/value rows are reconstructed from the ledger. The reviewed producer places original-gradient capture before the primary optimizer update, saves the raw archive, verifies readback, and includes compression/readback and its local receipt write in `train_cpu_ns`.

## Whole-cost and binding attribution

Each cost cell must have a successful complete process, the exact planned number of queries, fresh-root accounting, a full CPU value equal to native lifetime plus client CPU once, and binding events consistent with the query's handle/scope/ordinal/reset. Trace-blind records must differ from actual trace features only by zeroing the final two neural inputs; real trace state still advances.

Cost pairing matches kind, measurement window, lane, context, query count, cap and resource regime. Fixed-logical parity requires matching policy, chosen move, root value, model identity and logical iteration count. Equal chosen moves alone cannot earn equal-work credit. CPU-limited comparisons do not acquire an equal-work claim.

The macro computes means within each lane, equal lane weights within each declared family, then equal family weights. Missing lanes/families are rejected for cost aggregation. Log ratios are aggregated and exponentiated, rather than mixing arithmetic and geometric ratio estimands. Per-query additive savings retain the declared session length. Repeated windows are grouped under one semantic comparison and explicitly do not add independent strength trials.

The binding factorial consists of G's static paid-gate comparisons under `legacy155`, gate-only, model-only and combined binding. Its conclusions must remain scoped to that paid-gate factorial. The code does not support applying those factorial gains directly to bare F/M or all temporal controllers without their separate main-arm evidence.

Nested operation/header/gate timers remain diagnostics and are never added to lifetime CPU. Memory gauge/cumulative-counter observations are summarized as observations, not invented additive unique allocations. Gate acquisition target CPU and full acquisition/setup CPU remain separate.

## Gate gradient evidence

The gate analyzer requires three actual fits with 512 updates each and validates G's 12-by-8 and T/B's 14-by-7 parameter shapes and actual count of 113. It reads all four original float64 gradient tensors for every one of the 512 steps, verifies byte identities and recomputes every recorded norm. It validates acquisition manifest/pair/log identities, active versus terminal row treatment, final native-operation targets, complete pair-arm CPU and exclusion of overlapping coordinator CPU.

The source states the correct capacity boundary: equal parameter count is not equal expressive power or equal runtime cost. Training MSE is labeled training MSE. The analyzer cannot by itself prove positive heldout effect or timing benefit from those arrays.

## Game outcomes and coverage

Only completed native terminal games with successful processes can have a numeric outcome, and the perspective is checked against `outcome_first` and the candidate's player. Unknown/failed/censored outcomes remain unknown. Bounds complete unknown outcomes adversarially; they are explicitly not confidence intervals. Byte-identical weight models are counted as alias controls and excluded from strength credit.

If alias exclusion empties a lane/family, it remains as empty coverage with the full interval rather than disappearing from the macro denominator. The analysis retains shared-baseline, shared-model, opening and repeated-window dependence; it makes no Elo, posterior or confidence statement. External comparisons retain their separate compatible-route/unequal-budget diagnostic scope and do not receive allocation credit.

## Test evidence read, not rerun

The existing `analysis_agent/verification/TEST03.log` at SHA256 `db728b9e8c4cd260a91e1ead1567bec53f51c8b613076d05179d44dd35d21cf3` reports 29 synthetic tests passed. The source includes all eight fit modes, zero-direction Q, coherently rehashed false gradients/steps, provider/count/context tampering, unknown outcomes, missing family/alias handling, binding receipt tampering, all 512 gate norms, repeated-window separation and the same-action/different-work counterexample.

Those fixtures test the reconciler's acceptance/rejection behavior. Actual campaign files still must pass the analyzer under their frozen source identities. No additional optional test loop was started for this review.
