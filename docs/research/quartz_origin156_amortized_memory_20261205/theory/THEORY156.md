# Origin156 constructive theory: computation reuse, protected correction, temporal memory

Parent scientific revision: **33dab1ff1a06b162fdb64c5401159fb22ff58026**. This file is a theory-agent artifact for the root's R01–R10 sequence. It contains direct proofs, computational forms and finite checks. The root owns publication, stage numbering, coding, measured performance and final acceptance.

The local parent files were byte-identified before use: fit155.py ddfc65a11aae1e253113b1ebe353dcb4812ebba9d70737cf5ade0dd2246739de; research155.py 7a84536aa4adee707717427c73962c0564d990493256343abfe162644251c165; gate155.py 6498b58ecb02dbb29528689e576803301bd11c4b883cb035678cdbe61c7c184b; NEXT156_SPEC.md 22f910409cd99c3a143d44e35f74f96fba164d2a7ce2cb3e90309327123c6a82. The actual local fit path is origin155_build/learning_agent/fit155.py.

## Scope and conventions

Costs use one common measured CPU-time unit; whole-process costs and nested diagnostic counters are distinct. Losses use natural logarithms and are dimensionless. Every algebraic identity below is exact over the stated real/rational domain. Floating point implementations have their own deterministic-kernel and observed-loss obligations. No measured speedup, training benefit or game-strength result is supplied by this file.

The original objective is eventual root-decision quality per paid computation. The new proposals target the overhead found in155 and retain exact evaluator identity, fresh live N/W/M2, causal controller observations, protected post-base updates and explicit full cost. Native timing-derived features can change after optimization. Consequently a pointwise gate identity at the same feature vector is weaker than identity of an entire adaptive execution trace.

The ten entries are corpus-scoped proposed additions. Prior155's reserve NEXT156_SPEC already names broad directions. Novelty here is the explicit construction/derivation that makes each direction executable; it is not a claim of new general mathematics. Search scope and exact matches are recorded separately in THEORY156.json.

| Stage candidate | Claim | Concrete new construction | Immediate consumer |
|---|---|---|---|
| N156-R01 | L1 | Immutable evaluator/gate capability with pointwise substitution | Bound native model/gate handle |
| N156-R02 | L2 | Residual-aware whole-session amortization bound | Cold/long-session experiment and cost allocation |
| N156-R03 | L3 | Finite-mask, actual-mass, tie-faithful head pullback | Algebraic protected correction |
| N156-R04 | L4 | Sample Gram computation of head norms and logit directions | Small-batch correction arithmetic |
| N156-R05 | L5 | Whole-segment inactive hinge certificate | Skip certified inactive row work |
| N156-R06 | L6 | SPD-metric halfspace projection with exact KKT solution | Preconditioned correction candidate |
| N156-R07 | L7 | Snapshot-substitution theorem for frozen hidden/value computations | Cached representation, unchanged guard contract |
| N156-R08 | L8 | Optimal stopping retention recurrence and perturbation bound | Episode-valued memory selection |
| N156-R09 | L9 | Causal product traces with explicit extra-information witness | Two extra temporal gate inputs |
| N156-R10 | L10 | Passive coupled-state invariant box and two-step contraction | Bounded coupled demand-state reserve |

## L1. Immutable artifact capability and conditional substitution

**Objects and hypothesis.** Let b be complete immutable serialized bytes, s a schema/decoder version, a the arithmetic contract and P(b,s,a) the deterministic parsed object. Its invocation is E(P,x). A capability binds (b,s,a) once; replacing b, s or a creates a new capability. For an evaluator, x contains the full typed rule/history/action inputs required by the existing contract. For a gate, x is its actual observed feature vector and the routing contract additionally includes ordinal and override state.

**Claim.** For the same (b,s,a,x), substitution of a pre-parsed P for repeated deterministic parsing preserves E exactly under the same execution arithmetic. For gate routing it preserves the raw score and routing decision when ordinal/override are also equal.

**Proof.** The deterministic parser maps the same arguments to the same parsed representation. E is called on that representation and the same x under the same arithmetic; substitution replaces a subexpression by its value. The routing predicate is a deterministic function of score, ordinal and override. This proof does not identify different x.

**Boundary that matters in Quartz.** Historical forward CPU and fast/slow timing features are inputs. Binding can change caches, measured times and later x. It can also change CPU stopping. Therefore E(P,x)=E(P,x) gives no equality theorem for the full resulting adaptive trace. Check frozen-logical action/policy/value equality with sufficient physical and CPU limits, and measure each actual trace at CPU thresholds.

**Minimal counterexample to a path/mtime key.** A one-output gate with all other weights zero has score +1 for bias bytes b1 and -1 for b2. Overwriting the same path while preserving mtime changes the invocation. A path key reusing b1 does not implement the b2 invocation. Complete immutable bytes or an authenticated binding identity is the input contract.

**Computational form.** Read/validate/parse once, store an owned immutable capability, invoke by handle. Charge the binding event. Terminal paths that need no model retain their zero-load semantics. Mutable evaluator state is a separate argument, not inferred from the static weight digest.

Evidence: **derived**; source inspection identifies the repeated parse/load consumer. Native implementation parity remains a coding obligation.

## L2. Residual-aware amortization with timing feedback

Let n be a declared number of invocations. Decompose measured legacy cost as C_i^L=l_i+r_i^L and bound total cost as B+sum_i r_i^B, where B includes one-time binding and final binding destruction, and l_i is the removed per-invocation loading work. The r terms contain every remaining cost, including differences induced by caches, changed timing features, routing and stopping.

Then the exact total saving is

\[
S_n=\sum_{i=1}^n l_i-B+\sum_{i=1}^n(r_i^L-r_i^B).
\]

If l_i>=ell and r_i^B-r_i^L<=epsilon for every included invocation, then

\[
S_n\ge n(\ell-\epsilon)-B.
\]

When ell>epsilon, n>B/(ell-epsilon) is sufficient for strictly positive savings under these hypotheses. The bound is sharp: choose l_i=ell and r_i^B-r_i^L=epsilon. For ell<=epsilon the lower bound gives no positive guarantee; this is a statement about the bound, not a no-go for binding.

For a declared random session length N with finite expectation and the same deterministic bounds, E[S_N]>=E[N](ell-epsilon)-B follows by finite/integrable summation. If B, l or residuals depend on session type, condition on that type and integrate rather than substituting a favorable average.

The accounting formula permits observed paired complete-session deltas directly. A nested gate-load timer is not causal evidence that residuals are zero. Reuse acquisition/setup costs are charged once per declared deployment unit, with no double counting of nested client CPU. The fixed-logical and CPU-threshold estimands remain separate.

Exact finite witness: B=7,ell=3,epsilon=1 gives lower bounds -7,-5,-1,+1 at n=0,1,3,4. **Derived**, with this rational witness **numerically checked**.

## L3. Algebraic policy-head gradients for the actual objective

Freeze the post-base hidden matrix H in R^(n x h), append a bias column to obtain Hbar=[H,1], and write head parameters as Theta in R^(A x(h+1)), so Z=Hbar Theta^T. This freeze is local to the current post-base checkpoint, not shared across primary SGD updates.

For row s let M_sa be a legal indicator, p_sa>=0 the stored target with p_sa=0 on illegal actions, and m_s=sum_a p_sa its actual mass. The implemented masked logits are Ztilde_sa=M_sa Z_sa+(1-M_sa)L with finite constant sentinel L. Define pi=softmax(Ztilde).

The CE head residual is

\[
E^B_{sa}=\frac{M_{sa}}{n}(m_s\pi_{sa}-p_{sa}),
\qquad \nabla_\Theta f=(E^B)^T\bar H .
\]

**Derivation.** Differentiate m_s logsumexp(Ztilde_s)-p_s dot Ztilde_s. The derivative with respect to masked logits is m_s pi_s-p_s. The mask's Jacobian is diagonal M_s; the averaging contributes1/n. Then dZ=Hbar dTheta^T and the Frobenius pairing gives the stated pullback. The value MSE has zero head derivative under the hidden/value freeze.

The finite sentinel remains in the softmax denominator. It is not silently replaced by -infinity. The true target mass is not silently replaced by1. In particular the mistaken residual pi-p is not shift-orthogonal when m!=1 even in an all-legal row.

For the implemented hinge, let B_sa be the best-action mask. Define best index j_s as the selected maximum of the actual masked best-logit computation, and i_s as the selected maximum of the actual masked array (gap+Z-zbest). The complete selected computational pullback, including a finite sentinel winning either maximum, is

\[
E^H_{sa}=\frac{M_{s i_s}}{n}
  (\mathbf1_{a=i_s}-B_{s j_s}\mathbf1_{a=j_s}).
\]

The outer masked_fill differentiates to M_(s,i_s); the inner best masked_fill differentiates to B_(s,j_s). When both selected maxima come from their valid supports, this reduces to

\[
E^H_{sa}=\frac1n(\mathbf1_{a=i_s}-\mathbf1_{a=j_s}),
\qquad g_H=(E^H)^T\bar H.
\]

The selection must use the same arithmetic order and tie rule as the reference implementation. In float32, maximizing gap+Z before subtracting zbest need not select the same index as maximizing the already rounded gap+Z-zbest array. A computational equality test must compare the actual tensor expression, not a real-arithmetic rewrite.

Two implementation witnesses make these restrictions concrete. With sentinel L=-7, logits(-8,-6), gaps(0,1), legal mask(1,1), and best mask(1,0), zero-based i=j=1 is selected but the actual gradient is(0,1), whereas the unmasked e_i-e_j formula would return0. For float32 logits(1,2,-2^28), gaps(1,1,0), and best index2, the actual gap+Z-zbest array rounds to(2^28,2^28,0), selecting index0; maximizing gap+Z first would select index1. Native156's independent checks reproduce both examples. Parent155 captures gradients before rejecting an active sentinel, so the new algebraic stream must implement the complete mask Jacobian or explicitly record a changed early-rejection contract.

The official [PyTorch2.15 torch.max documentation](https://docs.pytorch.org/docs/2.15/generated/torch.max.html), retrieved2026-12-05, describes first-index selection and indexed gradient propagation for a dimension-specific reduction, unlike its all-dimension reduction and amax tie behavior. This source supports the operator distinction; the deployed Torch version, actual expression and kernels still require the coding-phase parity check.

For an arbitrary direction U, the exact right derivative of a tied max is the maximum slope among all tied active indices. Thus the selected subgradient is a direction proposal; the existing right-derivative/envelope check remains authoritative for the real segment.

**Computation.** A single hidden computation supplies both head pullbacks. The two full autograd head calls can be replaced by explicit matrix products under a newly identified implementation, while primary SGD and original-gradient capture retain their own provenance. “Original algebraic gradient computed before mutation” is the appropriate description of the new stream.

Evidence: **derived**. SymPy and Wolfram independently returned zero residuals for the three-action CE derivative identities. A finite set of128 masked, non-unit target mass cases compares the pullback directional derivative with centered differences; worst absolute discrepancy is 3.6399439018452995e-11. This does not establish Torch bit parity.

## L4. Sample Gram arithmetic and the head-induced metric

For arbitrary residual matrices E,F in R^(n x A), define g(E)=E^T Hbar and K=Hbar Hbar^T. Then

\[
\langle g(E),g(F)\rangle_F
=\operatorname{tr}(E^T K F),\qquad
\bar H\,g(E)^T=K E .
\]

**Proof.** Cyclically permute the finite matrix trace:
tr(g(E)^T g(F))=tr(Hbar^T E F^T Hbar)=tr(E^T Hbar Hbar^T F).
The second identity follows by direct association. All shapes are finite and specified.

For d=-g(E_H)-beta g(E_B), the affine logit direction is U=-K(E_H+beta E_B). The norm and cross term used by beta can be computed in the sample Gram metric. Parameter updates still require the actual head direction, but only its final combination must be formed if full separate-gradient recording is not the production contract. If both raw gradient streams are required by the research contract, record them and charge their work.

This does not guarantee K arithmetic is faster. With n training states, h hidden units and A actions, explicit paths and sample-space paths have different costs: forming K costs O(n^2 h), applying it costs O(n^2 A), while direct head pullback costs O(n h A). For n=32,h=32 neither expression is automatically dominant; use K only when amortized reuse and measured costs justify it. Its immediate value is an exact alternate formulation and a structured metric for further candidates.

K may be singular; these identities require no inverse. Exact rational checks and128 float64 checks verify the two forms on the stated finite inputs. Largest logit-direction discrepancy4.440892098500626e-16; largest inner-product discrepancy1.7763568394002505e-15. **Derived**, finite checks recorded.

## L5. Whole-segment zero-hinge certificate

For a row, let J be a nonempty subset of legal actions with gap_j=0, while all gaps are nonnegative. Define

\[
h(t)=\max_{i\in A}\{b_i+z_i+t u_i\}
-\max_{j\in J}\{z_j+t u_j\}.
\]

Then h(t)>=0. Fix j in J and T>=0. If, for every legal i,

\[
b_i+z_i-z_j\le0,\qquad
b_i+z_i-z_j+T(u_i-u_j)\le0,
\]

then h(t)=0 throughout [0,T].

**Proof.** Each displayed difference is affine in t and is nonpositive at both endpoints; it is nonpositive on their convex hull. Consequently the upper maximum is at most the anchor z_j+t u_j, which is at most the lower maximum. Nonnegativity forces equality.

This cheap anchor certificate is sufficient, not necessary. For a complete certificate, partition [0,T] at the best-envelope breakpoints. On each subinterval the best envelope equals an affine active branch. Check the endpoint inequalities on each subinterval. Piecewise continuity includes ties and breakpoint endpoints.

If all row hinges are exactly zero at the baseline, their nonnegative mean cannot have a strictly negative right derivative. Therefore the strict joint-descent version of the real R07 rule has no admissible direction there. A floating observation equal to zero alone is not this real certificate.

**Tie counterexample.** Take z=(-1,-1,0), b=(1,1,0), J={3}, u=(-1,1,0). The upper intercepts are all0. Selecting the first max gives subgradient dot u=-1, while the actual right derivative is max(-1,1,0)-0=+1. A selected gradient is insufficient to certify hinge decrease.

**Consumer.** Certify rows whose hinge remains inactive along an already proposed segment and avoid their envelope work. The entire candidate still passes the saved-model computational loss guard. Any scheduling that skips a correction altogether is a distinct algorithm, even if it preserves the local nonincrease contract.

Finite exact check:729 intercept/slope configurations,103 positive fixed-anchor certificates,1751 checked rational segment points. The proof, rather than these points, supplies the whole-segment conclusion.

## L6. Metric projection as a new guarded direction candidate

Let M be a fixed symmetric positive-definite metric on the flattened policy-head parameters, g_B!=0 and gamma>0. Consider

\[
\min_d\frac12(d+M^{-1}g_H)^T M(d+M^{-1}g_H)
\quad\mathrm{s.t.}\quad
g_B^T d\le-\gamma g_B^T M^{-1}g_B .
\]

Write a=g_B^T M^{-1}g_B>0 and c=g_B^T M^{-1}g_H. The unique minimizer is

\[
d_*=-M^{-1}(g_H+\beta g_B),
\qquad\beta=\max(0,\gamma-c/a).
\]

**Proof.** The objective is strictly convex and the feasible halfspace is nonempty, since -gamma M^{-1}g_B lies on its boundary. Stationarity of the Lagrangian gives the stated d with beta>=0. The constraint residual is a(gamma-beta)-c. If gamma-c/a<=0 choose beta=0; otherwise choose beta=gamma-c/a so the residual vanishes. Complementarity and stationarity hold, proving the unique optimum.

This solves a selected linearization. For a nonsmooth hinge g_H^T d need not equal its right derivative. Compute the actual a,b,tau,Ldir as in155 and retain the serialized float32 nonincrease guard. Diagonal positive feature-scale metrics are an executable reserve; keep a scalar lower bound on diagonal entries to avoid numerical singularity. M=I recovers the existing155 direction, while a nontrivial M is the new candidate.

Finite check:64 SPD diagonal metrics, dimensions1–8, KKT residual at most4.440892098500626e-16. No training or convergence benefit follows from the KKT identity itself.

## L7. Snapshot substitution for cached hidden/value computations

Define a computational snapshot S=(input bytes, hidden parameter bytes, value parameter bytes, dtype, deterministic kernel/shape contract). Let H=Hidden(S), V=Value(S). During a correction only policy-head bytes change, and a candidate's nonpolicy bytes are checked equal to S after serialization.

**Claim.** Under this deterministic computational contract, evaluating the saved candidate policy head on cached H and retaining cached V returns the same logits/value that its full forward would obtain from S, provided the same policy kernel/arithmetic order is invoked. Therefore a loss guard computed from these logits and V is a guard on that saved candidate's computational function.

**Proof.** The full forward factors as Hidden(S) followed by Policy(H,Theta) and Value(H,S). Equal hidden inputs, bytes and deterministic kernel give the same H. Equal value bytes give the same V. The candidate differs only in Theta, so its full policy computation equals the same Policy call on H. Substitution into the unchanged computational loss yields the same value.

**Cache invalidation.** Every base SGD step can change hidden/value bytes, so it creates a new snapshot. Dataset, mask, target, batch order, dtype, shape or numerical backend changes also invalidate dependent cached losses. Caching through primary SGD without a separate proof is invalid: a one-hidden-unit model whose hidden weight changes from1 to2 on x=1 changes the head input.

The155 source performs a baseline full forward, a separate hidden forward for its affine guard, and a candidate full forward. Sharing the post-base H can remove two repeated hidden-layer evaluations per attempted correction under this contract. The affine hidden layer's avoided multiply-add count is approximately2 n d h, excluding activation, memory traffic and all other overhead. This is an operation-count target, not a timing result. Keep identical instrumentation policy when comparing old and new algorithms.

Evidence: **derived under the deterministic kernel contract**. Torch saved-model parity is a required coding discriminator. A cached NumPy implementation alone cannot certify PyTorch behavior.

## L8. Episode retention as finite optimal stopping

At time t let an already evaluated capsule have one-step expected gross saving p_t g_t, retention cost c_t>=0 and probability a_t in[0,1] of remaining valid/reachable for the next stage. Conditional on the declared information, future values/rewards are the specified deterministic forecast sequence. Eviction ends this capsule's opportunity; retaining yields r_t=p_t g_t-c_t and, with probability a_t, continuation.

For a horizon H with V_H=0, the optimal expected incremental value is

\[
V_t=\max\{0,\;r_t+a_tV_{t+1}\}.
\]

**Proof.** At H no further gain exists. At earlier t the two available actions have value0 and r_t+a_tV_{t+1}; their maximum is optimal by backward induction. This is a complete theorem for the specified two-action model. State-dependent observed rewards require conditioning the continuation on the next state; replace a_t V_{t+1} by the appropriate conditional expectation.

An initial acquisition cost k0 is worthwhile in this model precisely when -k0+V_0>0. A negative one-step r_t can be retained if a_t V_{t+1}>-r_t, giving a constructive delayed-payoff route.

For two reward forecasts r,rhat with the same a, nonexpansiveness of max(0,x) implies

\[
|V_t-\hat V_t|
\le\sum_{j=t}^{H-1}\left(\prod_{k=t}^{j-1}a_k\right)|r_j-\hat r_j|.
\]

**Proof.** One step gives Delta_t<=|r_t-rhat_t|+a_t Delta_(t+1); iterate to the terminal zero. A lower confidence/robust reward sequence gives a monotone lower value because max and multiplication by a>=0 are monotone.

**Consumer.** Replace a purely instantaneous retention score with an episode-value target; measure forecast error and pay acquisition, maintenance, retrieval and controller costs. Deterministic revival is not an inverse-propensity estimator. Recalled evaluated payloads and unevaluated pruned frontier identities remain distinct.

Finite exact check:80 reward/survival instances with H in0–12,549 distinct retained-prefix strategies enumerated, Bellman optima and reward perturbation bounds verified using Fractions.

## L9. Causal pair-product traces and explicit information separation

For observed channel pairs i_k,j_k, define xi=softsign(x)=x/(1+|x|), so |xi|<1 for finite x. Initialize q_k=0. At successful active trace/trace-blind invocation t, route using the CURRENT12 header features and PREVIOUS q_k,t. After routing/search, update

\[
q_{k,t+1}=\lambda_k q_{k,t}+(1-\lambda_k)\xi_{i_k,t}\xi_{j_k,t},
\quad0\le\lambda_k<1.
\]

The root's native proposal uses pairs(4,5),(7,9), rates(1/2,9/10), and a14->7->1 gate. Existing header components are clipped to[-16,16], giving the stronger ideal-real bound |q|<=256/289. These are uncentered coactivation traces, not centered statistical correlations. Parameter count is14*7+7+7+1=113, equal to12*8+8+8+1. Equal count does not establish equal expressive power or runtime.

**Bound and causal proof.** The product lies in[-1,1] and the update is a convex combination, so induction gives |q|<=1. q_t is a function of observations strictly preceding t; using it before the update excludes the current search result. For nonnegative channels q stays in[0,1].

**Extra information beyond independent marginal EMAs.** For this generic representation argument only, take abstract already-normalized bounded histories xi^(g)=(4/5,-1,3/10) and eta^(g)=xi^(g) or eta^(g)=-xi^(g), with zero initial traces. Feed these values directly to the marginal and product accumulators; do not apply softsign again. This closed-unit-interval example is separate from the native finite-raw-input domain: its value -1 is not the softsign image of a finite raw input. Both channels have final EMA0 for each rate1/2 and3/4. At product rate1/2,

\[
q^+=3/8,\qquad q^-=-3/8.
\]

Set the next query's current channels to zero in both histories. Thus these current inputs and both marginal timescales agree, while the product trace distinguishes the histories. This proves a representation separation on the stated generic bounded-channel domain.

For an equal mixture of these two histories and conditional saving m=gamma q with gamma>0, coarse information has mean0, while the product-aware best binary routing obtains gross expected value3 gamma/16. It pays if this exceeds the additional full cost. This is a toy witness for possible information value; it does not assert that the Quartz header realizes these histories or that an actual trained gate benefits.

**Finite nonnegative softsign-range witness.** Set X=1/2+xi^(g)/4 and Y=1/2±xi^(g)/4. Their entries lie strictly between0 and1. Their marginal EMA states agree at rates1/2 and3/4; product states at rate1/2 are31/128 and25/128. Each input has a finite nonnegative raw preimage X/(1-X) under softsign. Matching actual boolean/count/timing header constraints remains an implementation/domain obligation.

**Native reset contract.** Initialize at new session/open. Preserve across ordinary state advance within the same declared episode. A successful explicit rebind creates a new binding handle and resets binding-local trace/event state; it preserves the general query ordinal. A failed bind leaves all old state unchanged. Terminal and static/bare queries do not update trace state; a terminal successful search still consumes the general query ordinal. The training sequence builder must use these same episode/reset points. Resetting each query destroys the intended information, while using the post-update q for the same decision changes the causal predictor.

The blind ablation must pay the same trace update and storage cost while zeroing the two trace inputs to its predictor. Plain static controls and trace-equipped controls need separate labels. The trace is an inexpensive correlation-memory construction inspired by temporal-state models, not an implementation of the full CTM architecture.

## L10. Passive coupled demand state with a uniform contraction

For bounded demand u_t in[0,1], let

\[
\begin{pmatrix}x_{t+1}\\y_{t+1}\end{pmatrix}
=A\begin{pmatrix}x_t\\y_t\end{pmatrix}
+\begin{pmatrix}a\\0\end{pmatrix}u_t,\quad
A=\begin{pmatrix}1-a-c&c\\b&1-b\end{pmatrix},
\]

where a>0,b>0,c>=0,a+c<=1,b<=1. This couples a driven fast state and a retained slow state with O(1) update work.

**Invariant box.** Each next coordinate is a convex combination of values in[0,1], so the unit square is invariant.

**Two-step contraction.** A has nonnegative entries. The row sums of A^2 are1-a(2-a-c) and1-ab. Since2-a-c>=1>=b,

\[
\|A^2\|_\infty=1-ab<1.
\]

Two trajectories with the same future inputs obey
\[
\|\delta z_t\|_\infty
\le(1-ab)^{\lfloor t/2\rfloor}\|\delta z_0\|_\infty .
\]
The one-step matrix norm is1, so the odd remaining factor does not enlarge the bound. The bound is uniform in time and initial states for each fixed admissible triple(a,b,c). It does not give one contraction factor below1 for the entire parameter family as a or b tends to0; adaptive coefficients require additional uniform lower bounds and a separate product-of-matrices argument. For constant u, the unique equilibrium is(u,u), because det(I-A)=ab>0 and substitution verifies it.

This gives boundedness and forgetting under declared passive parameters; it does not supply a memory-capacity theorem. With constant coefficients and distinct eigenvalues, the linear system can be diagonalized into two modes. Its useful contribution is the coupled state/parameter contract and explicit stability bound, while the nonlinear product trace in L9 carries the separate information witness.

Finite checks cover27 rational parameter triples and five bounded input events; SymPy and Wolfram verify det(I-A)=ab. The displayed proof supplies the uniform contraction.

## Independent verification and source boundaries

The author of these derivations performed a **self-review**, applying Mathbox proof-audit's typing, boundary, sign, source and finite-coverage checks. Primary verdict on the ten mathematical statements: **proved as written under their explicitly stated hypotheses**. This is not a claim of an independent agent audit. Parent review can use the raw proofs and code without adopting this verdict.

Native156 additionally performed an independent focused review of L3/L7/L9/L10 and five hand-selected numerical check families. It identified no fatal error in the scoped statements, requested the L9 normalized-input and L10 fixed-parameter clarifications, and supplied the finite-sentinel and float32 tie-order witnesses now stated in L3. Its raw check script and result are stored separately under native_agent/check_review156.py and native_agent/THEORY_REVIEW_CHECKS156.json; these checks do not establish runtime Torch parity or performance.

The numerical checks use NumPy2.3.5, SymPy1.14.0 and Python3.12.16. The installed Mathbox bounded runner records input hashes before/after, seed, one-core/thread limits, exit status, output digest and runtime in finite_run156/manifest.json. Its validator reported a valid completed evidence record. Local Torch is unavailable; production arithmetic parity remains assigned to coding.

WOLFRAM156_RAW.json preserves both actual evaluator replies. The first invocation reports an undefined-symbol warning but outputs zero CE derivative residuals and the correct characteristic/determinant. The second invocation uses local symbols and outputs the exact Gram, trace and determinant identities without that warning. The context tool returned no direct topical search results; its general neural-network documentation is not used as evidence for these proofs.

## Coding handoff and decisive comparisons

1. L1/L2: bind complete model/gate bytes and exact schema/arithmetic semantics; charge once and measure cold/long-session complete costs. Compare same-feature gate scores separately from adaptive trace outcomes.
2. L3/L7: make one post-base hidden/value snapshot; compute actual-mask gradients explicitly; preserve the primary optimizer, target bytes, tie ordering and serialized candidate guard. Compare old/new computational paths on ties, illegal masks, non-unit target mass, saturation, exceptions and byte fallback. Any changed roundoff trajectory is a separate evaluated arm, not silently an identical experiment.
3. L4/L6: retain Gram/preconditioned variants as distinguishable candidates until measured total cost selects them. Keep data/recording parity.
4. L5: only a whole-segment certificate justifies omitting an inactive hinge branch; a pointwise zero or chosen zero subgradient is insufficient.
5. L8/L9/L10: include temporal state provenance and reset semantics in both acquisition/training and runtime. Keep past-only updates, explicit blind cost, model identity and paid episode setup. The product witness supports representational potential; actual gains require the new heldout cost/learning/game campaign.

The preserved155 failures determine these consumers: G's full cost exceeded M, P's local guard cost5.646 times G's measured fit CPU, D degraded base loss, sparse eligible prefixes limited memory demand, and matching independent-EMA states can conceal temporal cross-channel information. Each mutation preserves the useful component while changing a concrete cost or information bottleneck.
