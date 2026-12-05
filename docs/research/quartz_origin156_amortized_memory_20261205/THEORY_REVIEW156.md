# Origin156 independent native/theory review

Review status: **no remaining critical mathematical defect found in the reviewed revision; coding remains on hold until the parent's R10 freeze**. This is a source/proof review plus five bounded independent check families. It is not native implementation verification, Torch parity, a speedup result, or a learning/game-strength result.

Reviewer: `/root/native156`, independent of the theory author. Date: 2026-12-05. Scope requested by the parent: L3 finite masks and tie arithmetic; L7 snapshot substitution; L9 causal lag/reset; L10 contraction. L1/L2/L4/L5/L6/L8 received a supporting consistency pass, not an additional empirical campaign. Mathbox proof-audit's typing, assumptions, computation and evidence-identity checks were applied, with the native design and parent155 source as the implementation boundary.

## 1. Reviewed identities and evidence boundary

The final reviewed theory text is `origin156_build/theory_agent/THEORY156.md`, SHA-256 **`ca21f4eff83ab417507be0bce03acee308fad4476433c668d8c906b15ea673d6`**. Parent scientific commit: `33dab1ff1a06b162fdb64c5401159fb22ff58026`.

| Artifact | SHA-256 | Review use |
|---|---|---|
| `origin156_build/theory_agent/check_theory156.py` | `fd089ed58344040fdef6a380933a068ba9c3dea3741f8530a5043bd2721a6478` | Read the actual finite checks and their mathematical scope |
| `origin156_build/theory_agent/finite_run156/manifest.json` | `94cc28e26349ec43a7fff624df48fe534a79bf2876210e87fa869d169c4ececd` | Input/output hashes, finite runtime, environment and explicit nonclaims |
| `origin156_build/theory_agent/finite_run156/results.json` | `2e0ca4215726cbb544005e8e0a8b5fd3235c2d344c3f41e9c61300bcb8a8c7c1` | Author's recorded finite results; not reclassified as independent execution |
| `origin155_build/research155.py` | `7a84536aa4adee707717427c73962c0564d990493256343abfe162644251c165` | Actual loss, finite sentinel and expression ordering |
| `origin155_build/learning_agent/fit155.py` | `ddfc65a11aae1e253113b1ebe353dcb4812ebba9d70737cf5ade0dd2246739de` | Gradient capture, post-base snapshots, candidate roundtrip and observed-loss guards |
| `origin155_build/native_code/src/mcts/memory155.rs` | `40eca660f3edce2c00af6e575beee7c5086bbb80158ea4ca83a11334ef0ff3bb` | Gate/parser arithmetic, header semantics and existing revival |
| `origin155_build/native_code/src/mcts/state152.rs` | `ed5dc32627ae9c3d86fa9715e3b1ef82c7a42e8003cd314e6b4f30f74e32bfb6` | Search order, terminal skip, success ordinal and file-loading behavior |
| `origin156_build/parent_source/src/mcts/hetero139_nn.rs` | `26148127418f25a70762d3e8421df76bf1cbd9d39963f73212baef9df9e1823e` | Pure immutable SmallNet evaluator |
| `origin156_build/native_agent/DESIGN156.md` | `d552fee331875d5396eeefd687401712f5562310407ad4380e3b3f2671698abc` | Planned bind/model/gate/state/cost contract; not implemented |
| `origin156_build/native_agent/check_review156.py` | `4c9b631390c4ff6e12807ba39832a2ec3eb72f96f52153fe97b5f4589ee85782` | Independent hand-selected Fraction/NumPy witnesses |
| `origin156_build/native_agent/THEORY_REVIEW_CHECKS156.json` | `0b0ae4d628684f6e3f4f76cbd9083a7ab8af1e174364d5902b86a755a49025f6` | Independent execution: exit 0, five check families, zero random samples |

The independent check result pins the theory text at its then-current `d65d42999723da585aa7a1b8674a1e4f3546acc541f1739ab419b1daea4f7d07` revision. The author subsequently inserted the generalized L3 mask Jacobian and the two review counterexamples. That final textual delta was read directly; the unchanged independent run is not falsely presented as having consumed the later text. The author's original finite manifest pins its script and parent sources, not the final proof Markdown. These are separate provenance facts.

## 2. Verdict and resolved revisions

| Claim | Verdict on the stated mathematical domain | Critical issue remaining? | Boundary to retain in coding |
|---|---|---|---|
| L3 | Correct finite-mask/actual-mass CE pullback; correct generalized selected hinge pullback | No | Actual max indices, mask Jacobians, reduction order and float32 kernels must be exercised |
| L7 | Correct conditional substitution for one immutable computational snapshot | No | Equality requires the same hidden/value function and policy/loss kernels; cached NumPy equality does not certify Torch |
| L9 | Correct causal recurrence and bounds; representation witnesses correct in their declared domains | No | Actual Quartz header feasibility and useful closed-loop information remain unproved |
| L10 | Correct invariant box and two-step contraction for fixed coefficients and the same forcing | No | No coefficient-family uniform factor and no adaptive-matrix or unequal-input contraction follows |
| L1/L2/L4/L5/L6/L8 | Supporting consistency pass found no algebraic contradiction in the written hypotheses | No identified defect | Their deployment, performance and coverage limitations remain as written |

Three concrete revisions were requested and inspected in the final text:

1. **L3 implementation-sensitive extension.** The earlier valid-support formula was mathematically correct but incomplete for replacing the parent's gradient stream on all attempted inputs. The final text now includes both mask Jacobians, preserves the reduced valid-support formula, and states the old capture-before-rejection ordering.
2. **L9 typing clarification.** The generic signed witness is now explicitly an already-normalized channel history; softsign is not applied a second time. Its endpoint `-1` is explicitly outside the finite-raw softsign image. A separate positive witness supplies finite raw preimages.
3. **L10 quantifier clarification.** “Uniform” now means uniform in time and initial states for each fixed admissible coefficient triple. It does not assert one strict factor across arbitrarily small positive `a,b` or a theorem for adaptive coefficients.

The L9 and L10 items were scope/notation ambiguities rather than a refutation of the intended algebra. The L3 extension closes a concrete implementation trap. No native, production, Git or remote mutation was made during this review.

## 3. L3: finite mask, actual target mass and selected maxima

### CE identity

For a row, let `M` be the legal mask, `p` the stored target, `m=sum(p)`, and `Ztilde = M*Z + (1-M)*L` for a constant finite sentinel. The real objective is

\[
f_s=m_s\operatorname{logsumexp}(\widetilde Z_s)-p_s^T\widetilde Z_s.
\]

The mask derivative is `diag(M)`, so the averaged logit pullback is

\[
E^B_{sa}=M_{sa}(m_s\pi_{sa}-p_{sa})/n.
\]

The head pullback follows from `dZ=Hbar dTheta^T`. The value loss has zero policy-head derivative because its branch and the frozen hidden computation do not depend on the policy-head parameters. No unit-mass or minus-infinity substitution is required.

The parent source agrees with this mathematical target: `loss_parts` uses `log_softmax(logits.masked_fill(~mask,-1e9),1)` and multiplies by the actual detached policy tensor before summing. The parent's gradient is a computational float32 gradient; the real pullback formula by itself is not a promise that an explicit residual/matrix multiply gives identical floating results to autograd's `log_softmax` backward and reduction kernels.

Independent finite case: `z=(-3,9,1)`, `p=(0.4,0,0.8)`, `legal=(1,0,1)`, direction `(0.3,1000,-0.7)`, sentinel `-2`. The finite sentinel deliberately has observable probability mass. The correct directional derivative was `-0.34026800637987764`; a centered difference gave `-0.3402680063269159`, absolute difference `5.296174609981108e-11`. The illegal derivative was exactly zero. Replacing the sentinel by minus infinity would produce `-0.37841654804549013`, a different objective derivative. This is a bounded witness, not a universal numerical error bound.

### Hinge mask Jacobians

The actual parent's expression is the dimension-specific maximum of

```text
(gap + logits - zbest[:,None]).masked_fill(~legal, -1e9)
```

where `zbest` itself is a dimension-specific maximum after `best` masking. Let its selected indices be `i` and `j`, and let `B` denote the best mask. The full selected pullback is

\[
E^H_{sa}=\frac{M_{s i_s}}{n}
\left(\mathbf1_{a=i_s}-B_{s j_s}\mathbf1_{a=j_s}\right).
\]

Both masks are needed. The familiar `e_i-e_j` reduction is valid when both selected indices are on their supports. This is a selected computational pullback; it is not a general assertion that a selected nonsmooth gradient equals a right directional derivative.

Independent invalid-support example: `L=-7`, `z=(-8,-6)`, `gap=(0,1)`, `legal=(1,1)`, `best=(1,0)`. Both selected indices equal `1`, but the best value is a constant masked sentinel. The actual gradient is `(0,1)`, not `(0,0)`. A centered directional check gave `1.000000000139778` against derivative `1`.

This matters even if production candidates with an active sentinel will eventually be rejected. Parent155 records the two gradients before `_finite_mask_inactive` rejects the candidate. A replacement that emits a purported original gradient and then rejects must either use the generalized Jacobian, or explicitly declare a different early-rejection and recording contract. The final theory text now states this requirement.

### Ties and arithmetic order

There is no algebraic permission to replace the actual expression's argmax by an argmax before subtracting `zbest` in float32. The independent example

```text
logits = (1, 2, -2^28), gap = (1, 1, 0), best index = 2
```

gives the actual float32 array `(2^28,2^28,0)`, whose first maximum is index `0`; maximizing `gap+logits` first selects index `1`. Best and outer support are valid here. This is a NumPy float32 arithmetic witness, not an execution of the deployed Torch operator. The coding discriminator must exercise Torch's actual dimension-specific maximum and its backward behavior; replacing it with `amax`, an all-dimension maximum, or an independently reordered expression is outside the substitution claim.

At a tied real envelope, the right derivative is the maximum of the active slopes, not the dot product of any arbitrarily selected maximizer's gradient. The existing real envelope check and the saved-candidate observed-loss guard remain necessary. L5's explicit `-1` selected slope versus `+1` right derivative counterexample is consistent with this limitation.

## 4. L7: exactly what snapshot substitution establishes

The proof is valid for a deterministic factorization

\[
H=\mathrm{Hidden}(S),\quad V=\mathrm{Value}(H,S),\quad
Z=\mathrm{Policy}(H,\Theta),
\]

with `S` fixed and only the policy head changing. A loaded candidate with unchanged hidden/value bytes has the same `H,V` under the same computational function. Using the same policy call on cached `H` and the unchanged loss computation therefore evaluates that candidate's function. This is a function-substitution result, not an empirical statement that every proposed refactor uses that same function.

The needed coding contract is concrete:

- Freeze only at the current post-base checkpoint. A subsequent base optimizer step invalidates the snapshot.
- Preserve the actual float32 hidden output for the computational candidate loss. A float64 affine copy is appropriate for the separate real line guard but does not replace the saved model's float32 computation.
- After serialization/load, verify that every nonpolicy parameter byte is unchanged, and evaluate the loaded policy parameters against the cached tensor. A comparison to the preserialization proposal alone is insufficient.
- Keep input values, batch order, shape, tensor layout/strides where kernel dispatch depends on them, device, dtype, backend, execution mode and numerical settings in the deterministic-function contract. In this scope the proposed SmallNet has no dropout or mutable hidden state; an added stochastic or stateful layer would invalidate the simple proof.
- Keep the exact mask, target and gap tensors and the same loss kernel/reduction order when claiming loss-guard equality. Equal logits alone is not equality of a separately rewritten loss.
- Preserve the candidate serialization checks, finite/sentinel checks, value-MSE equality, base/hinge nonincrease tests, rejection fallback bytes and gradient-stream provenance.

The parent's visible correction path does perform a baseline full forward, another hidden pass for the affine guard, and a candidate full forward. Reusing the post-base hidden matrix can remove two hidden evaluations **on attempts that reach those operations**. Early rejection changes actual realized operation counts. The expression `2 n d h` is an avoided multiply-add target, not a CPU-saving measurement. Snapshot creation, candidate copy/load, equality checks, recording and all other overhead remain charged.

No Torch or native execution occurred in this review. The next implementation's meaningful discriminator is the loaded-candidate full-forward path versus the cached path with the same kernels, including saturation, ties, illegal masks, non-unit target mass, wrong nonpolicy bytes, failed candidate serialization and exact fallback. Algebraic gradient construction can still differ numerically from autograd even when snapshot loss substitution is exact; label and evaluate that as the new arm rather than conflating the two claims.

## 5. L9: lag, reset and feasible information

The ideal recurrence is causal when query `t` routes with current observed header `x_t` and the stored preupdate `q_t`, then commits

\[
q_{k,t+1}=\lambda_k q_{k,t}+(1-\lambda_k)
\operatorname{softsign}(x_{i_k,t})\operatorname{softsign}(x_{j_k,t})
\]

once after a successful active trace query. Convexity proves `|q|<=1`; existing input bounds `|x|<=16` strengthen the ideal-real bound to `256/289` from zero. The latter is not a floating roundoff theorem. The implementation needs a finite-state check and a declared numerical tolerance/enclosure consistent with its scalar operation order. The pairs `(4,5)` and `(7,9)` are current native-header channels, not learned neuronal activities or a full CTM implementation.

The supplied native design preserves this causal contract if the implementation follows this order:

1. Validate budgets, ordinal capacity, binding identity, schema and active-mode prerequisites before stateful search work. Terminal searches retain their earlier skip path.
2. Read the current borrowed header without fetching future search results. Use the binding-local previous trace in the gate input.
3. Compute and validate a provisional next trace from this same prequery header; do not feed it back into the current gate.
4. Apply the current score and the declared revival/override predicate, then run the native search.
5. On success, commit exactly one trace event for trace/trace-blind mode and increment the general successful-query ordinal. Do not count a failed or terminal/static/bare query as a trace event.

The two clocks are deliberately different. A terminal successful query consumes the general query ordinal but no trace event. Rebinding resets the binding-local trace and event count, preserves the general query ordinal, and invalidates the prior handle. Failed binding preserves all old binding state. Ordinary state advance preserves trace within its declared episode. Training sequence reconstruction must use the same reset/event contract; indexing by row number or by all search calls would be a different predictor.

For the blind arm, compute and update the same trace state while zeroing only the two predictor inputs. Equal parameter count `113` does not establish equal speed or expressive power. Different learned T/B weights and resulting admissions are expected possibilities, not parity failures.

### What the separation witnesses do and do not prove

The signed generic history `(4/5,-1,3/10)` is valid as an already-normalized input directly into the accumulators. Interpreting it instead as raw input and applying softsign changes the two marginal EMA endpoints from zero to `43/936` and `11/416`; the independent exact check demonstrates the original notation hazard. The final text now distinguishes these domains.

The positive histories

\[
X=(7/10,1/4,23/40),\quad
Y^-=(3/10,3/4,17/40),\quad Y^+=X
\]

have matching marginal EMA endpoints at rates `1/2` and `3/4`, while their product states at rate `1/2` are exactly `31/128` and `25/128`. Each has a finite nonnegative softsign preimage lying within `[0,16]`. This was independently checked with Fractions. It establishes separation inside a generic normalized-input domain, including finite raw preimages.

It does **not** establish that the concrete Quartz pair histories can take these values. Header `4` is a Boolean root-candidate feature; `5` is a count/restore-limit ratio; `7` is a compatible/resident ratio; `9` is a function of prior measured root evaluation CPU. These channels have coupled reachability/count/timing restrictions. A native realizability proof or an actual closed-loop experiment is still needed before calling the witness a Quartz information gain. The final theory explicitly retains this limitation.

Historical timing features also connect L9 to L1/L2: immutable binding can change earlier CPU measurements, later headers and gate admissions. Same bytes and same current inputs imply pointwise equality; they do not imply equality of the evolving feature sequence. Source-bound reconstructed training traces from a forced acquisition policy are not a substitute for evaluating the trained gate under its own admissions.

Finally, the fixed SmallNet evaluator has no mutable internal state, so controller trace state does not change its mathematical output identity. Gate/binding identity and evaluator payload identity stay separate. If a future evaluator depends on plastic weights or hidden state, include that state in its identity or supply a valid invalidation/equivalence rule; L9 does not waive that requirement.

## 6. L10: fixed passive coefficients and common forcing

For the stated coefficients, both next coordinates are convex combinations of values in the unit interval. This proves invariance of the unit square from an initial state in that square. The difference between two trajectories under the **same input sequence** is `delta z_t=A^t delta z_0`.

Since the matrix entries are nonnegative, the infinity norm is the largest row sum. Direct multiplication gives

\[
A^2\mathbf1=
\begin{pmatrix}1-a(2-a-c)\\1-ab\end{pmatrix}.
\]

The constraints give `2-a-c>=1>=b`, so the second row sum is the maximum and `||A²||∞=1-ab<1`. Since `||A||∞=1`, even/odd powers give the displayed two-step bound. The degenerate allowed corner `a=b=1,c=0` has `A²=0`: all initial-state differences disappear after two steps. The zero-step/one-step cases follow directly from the identity and the one-step norm.

Independent exact checks covered five boundary-rich coefficient triples, including that nilpotent corner, `a+c=1`, `b=1`, and `a=b=10^-6`. Every affine-box corner with input `0` or `1` remained in the box. The small-parameter case has factor `999999999999/1000000000000`, making the absence of a strict parameter-family uniform factor concrete.

Different forcing cannot satisfy the same homogeneous contraction statement: two equal initial states with `a=1/2` and next inputs `0` and `1` have a state difference `1/2` after one step. An input-perturbation estimate would add its driven term. Time-varying coefficients require a product-of-matrices argument; checking each isolated `A_t²` is not sufficient to control arbitrary products `A_{t+1}A_t`. The final text explicitly avoids both extensions.

For constant input, `det(I-A)=ab>0` and substitution establish the unique equilibrium `(u,u)`. This supports bounded state and forgetting, not memory capacity, training improvement, root-decision improvement or a full physical-neural model. The positive forgetting rates and coupled state are a mathematically justified reserve candidate.

## 7. Finite-run interpretation and coding decision

The author's finite run reports 128 CE/Gram samples, 729 envelope configurations with 103 sufficient certificates, 64 diagonal-SPD KKT cases, 80 finite Bellman cases, one generic product witness and 27 coupled-state coefficient triples. The read script implements those bounded tests. The manifest records unchanged script/parent inputs and the result digest; the reviewed script and result hashes match it. The final positive softsign witness and generalized mask counterexample are covered by this independent review run, not retroactively attributed to the earlier author run.

The mathematical conclusions rest on the displayed derivations; the finite runs check selected computational forms and boundaries. Neither finite run supplies Torch/native parity, training benefit, heterogeneous-game results or speedup. The raw Wolfram receipts were not independently rerun by this reviewer; no separate Wolfram-verification claim is made here.

**Decision for the parent:** the reviewed mathematics is sufficient to freeze the proposed narrowly scoped coding hypotheses. Preserve the listed acceptance conditions and distinct arm identities. The parent can proceed to its already planned coding phase when R10 is complete; this review itself neither authorizes nor performs production implementation. Next decisive evidence is actual native binding/trace tests and paid whole-session experiments, plus saved-model Torch correction parity and the declared small-network learning study.
