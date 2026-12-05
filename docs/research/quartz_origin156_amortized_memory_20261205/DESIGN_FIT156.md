# Origin156 protected-head fit implementation contract (pre-R10 design)

Status: source review and implementation design only. No production156 code or remote experiment was executed for this document. Root owns R10 theory freeze, labels, data, campaign, Git publication and backup.

## Authorities and interface

Parent fit155.py SHA256 `ddfc65a11aae1e253113b1ebe353dcb4812ebba9d70737cf5ade0dd2246739de`; test_fit155.py `b1bec0dfc2740e1a863778bda370620d8ac1a38d66317ddba36f6ebeaad662be`; research155.py `7a84536aa4adee707717427c73962c0564d990493256343abfe162644251c165`. Theory156 L3 and L7 provide the mathematical bridge; neither claims float32 trajectory identity between P and Q.

Preserve `actual_fit(net, data, gaps, mode, artifact_dir)` as the public positional interface. Add keyword-only `api=None`; None imports `research156`, and tests may inject a compatible API explicitly. This eliminates the155 hard-coded research155 dependency without global `sys.modules` monkeypatching. Required API: `L.torch_runtime`, `L.bytes_net`, `L.load_net`, `L.__file__`, `loss_parts`, `measure`, and `__file__`. Model shape remains float32 CPU256→32 with policy/value heads. Root should factor the loss expression as `loss_parts_from_outputs(logits, prediction, data, gaps, lam=0.)`, and `loss_parts` should call it. Q uses that same expression after cached head evaluations. This avoids a second loss implementation drifting from the training objective.

Proposed labels accepted by fitter: F, M, G, T, B (ordinary SGD on their own externally provided teachers); D (ordinary objective with hinge coefficient0.25, if root retains this failed-parent comparator); P (exact inherited guarded autograd correction); Q (algebraic gradients plus cached hidden/value during guarded correction). The fitter does not choose teachers. Q/P must receive the same teacher targets, gap tensor, initial model, batch order and48 ordinary SGD updates. Primary learning rate0.08 and SGD semantics are unchanged. Root owns fixed-final-step selection and heldout/native game evaluation.

## Q computational transaction

For each Q iteration, first execute exactly the ordinary base step and contemporaneously record all six full-network primary gradients. Snapshot all parameter bytes at the resulting theta_B. This is Q's current comparator, not G's final network.

1. Compute `hidden = relu(net.hidden(x))` once in float32 with the same CPU kernel and batch shape as Net.forward; compute baseline logits through `net.policy(hidden)` and value through the unchanged value kernel. Cache hidden and value only for this correction.
2. Compute the authoritative loss via `api.loss_parts_from_outputs`. Preserve finite mask sentinel−1e9, actual target mass, exact expression order of `gap+logits-zbest[:,None]`, first-index `max` tie selection, and masks. Do not silently normalize targets or replace the sentinel by−∞.
3. Algebraic CE residual uses `M*(m*softmax(masked_logits)-policy)/n`. Policy weight gradient is residual.T@hidden, bias gradient residual.sum(0), with float32 outputs recorded **before any correction**. Hinge selected residual scatters +1/n at the same selected legal hinge index and−1/n at the same selected best index; if finite sentinel wins a selection, reject rather than treating its constant branch as a trainable logit.
4. Promote recorded head gradients to float64 for the inherited beta/projection and affine guard. Reuse hidden.float64 for z and directional u. Preserve actual envelope event/tie handling, strict real-direction conditions, candidate step construction and all finite tests. Q remains a distinct floating arithmetic algorithm; allclose head gradients do not establish byte-identical P/Q endpoints.
5. Serialize and load the candidate using the inherited complete model roundtrip and RNG-preservation contract. Verify every loaded nonpolicy parameter byte equals the snapshot. Evaluate the loaded policy on the cached hidden, keep the unchanged cached value, and apply the same authoritative float32 loss expression. Loaded/full-forward equality is a coding test obligation, not assumed from value equality alone.
6. Accept only when candidate base and hinge losses are each no greater than Q's own post-base values, MSE exactly unchanged, all sentinels inactive and all values finite. Otherwise restore every parameter byte of theta_B. A read/serialization/loss failure retains the original gradient prefix and failure model and raises as155 does.

No hidden/value cache crosses a primary update. There is no learned or persistent cache in the fitter. Snapshot parameters, inputs, dtype, batch shape/order, numerical runtime and exact loss source identify the cache contract.

## P preservation and accounting

Keep P's original `_correction` arithmetic and call order unchanged, except namespaced156 metadata and explicit API injection. Ordinary F/M/G/T/B are the same full-network SGD machinery, D retains its own auxiliary objective. Common archive compression, full-byte readback, acceptance ledger, serialization and parameter snapshots are charged for both P and Q. All arms retain primary streams; P and Q also retain base, hinge and direction streams with explicit provenance (`autograd` versus `algebraic_before_update`). Additional Q counters: algebraic head pulls, cached hidden rows, cached policy rows, cached value rows, candidate cached guard rows. Do not include these in `extra_head_gradient_calls`; that field remains actual autograd calls. Total measured fit CPU includes artifact serialization/compression/readback and receipt writing as in155.

The cost target is removing two head autograd traversals and redundant hidden/value evaluations per attempted correction. The exact runtime effect must be measured. Full-gradient recording and safeguard cost may dominate even after this change.

## Focused implementation verification after R10

- Red requirement: old155 rejects Q or lacks algebraic/cached path; preserve observed failure receipt before adding Q.
- Shared-loss snapshot parity: baseline and saved candidate cached logits/value/loss equal full forward on actual float32 CPU SmallNet for batch/action shapes, nonzero hidden features, masked targets, ties and saturated activations. Assert exact equality where same kernels/order imply it; diagnose any discrepancy before campaign.
- Gradient comparison: compare Q head residual gradients to autograd on the **actual expression**, legal masks, non-unit masses, hinge ties and nontrivial best supports. Record numerical discrepancy. Do not require unjustified byte identity of distinct CE arithmetic.
- Sentinel counterexample: selected illegal sentinel/near-sentinel maxima reject the correction without nonfinite JSON or a fabricated gradient.
- P regression: fixed inherited tiny fixture P final bytes and original stream arrays compare against parent155 using an isolated compatible API; no duplicate campaign credit.
- Ordinary SGD: F/M/G/T/B (and D if retained) equal independent48step SGD with actual captured primary streams.
- Q acceptance: actual nonzero hidden direction changes the saved policy head, leaves hidden/value bytes unchanged, records all48 attempts/streams and meets every accepted own-post-base loss check.
- Q fallback: incompatible or injected unsafe direction restores byte-exact theta_B. Changed candidate nonpolicy bytes, serialization failure and nonfinite loss preserve failure prefixes.
- Cache lifetime: two distinct base updates produce independently recomputed hidden snapshots; no reused H after optimizer.step.
- Archive integrity: unpickled arrays, dtype/shape/hash/step coverage, changed-tensor rejection, no recreated gradients presented as original.

Test fits are implementation evidence only. Production studies retain seed/root/source boundaries, unselected heldout outputs and whole-cost measurements under root's frozen campaign plan.
