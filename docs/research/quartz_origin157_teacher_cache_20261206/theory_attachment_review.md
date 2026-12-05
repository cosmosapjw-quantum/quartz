# Origin157: constructive theory transfer from the FRG/HoTT attachment

Date: 2026-12-06, Asia/Seoul. Author: delegated theory agent, independent of the author of the attached package. This is an intermediate research artifact for the root agent to integrate. No workstation, canonical repository, production model, or original attachment is modified by this artifact.

## 1. Evidence identity, original objective, and next consumer

The attachment's current-source contract names HEAD `fabe6098bac219c3242e4b915252bb8b1007ed64`, whole tree `ff4a17ba5160bfcbd024214cda38ab62b2587bf4`, and source subtree `9d540cf24d219b8f395e30a3871b9c03fe558e9a`. The root agent independently reported the live HEAD equals this attachment HEAD. The complete package manifest and file identities are checked by the accompanying script; the resulting receipt records mismatches instead of silently updating them.

Read directly: `NEXT157_SPEC.md`, `theory/THEORY156.md`, `THEORY_RESERVES156.md`, `THEORY153.md`, `THEORY155_AGENT.md`, `fit156.py`, `src/mcts/select.rs`, the attached `memory_route.md`, `teacher_transport.md`, `resource_algebra.md`, `ASYNC_CONSERVATION_R07.md`, and the preserved R06 correction. The separate combined PDF text is used as a locator, while specific proofs are audited against their unambiguous Markdown source.

The original objective remains root-decision quality per paid computation using an identical declared evaluator, with fresh live search statistics and an explicit resource contract. New student weights require a separately identified comparison. Reusing historical search visits as fresh samples, hiding setup, counting engine aliases as independent engines, or interpreting a teacher's policy as a single chosen move would change that objective.

The next primary consumer is **M teacher -> student -> common F deployment**, together with the cache-only `PC` correction comparator. The parent156 online M/F family-macro completion interval was `[-0.375,-0.125]`, while M-teacher/F-deployment student comparison was `[1/480,121/480]`. These are finite-panel completion bounds, not population confidence intervals. The former failure is retained; the latter motivates a new, independently generated panel. The specified priority also contains horizon-conditioned binding, Go first-divergence diagnostics, and actual matched-compute external comparisons.

The FRG package performed R1--R10 only. Its `production_mutation=false` and explicit no-C1--C10 scope mean that theorem/certificate completion is not production implementation completion. Its async failure is on general `process_job_tick`; Origin156 uses a serial route with virtual loss disabled. Fixing the former is useful implementation work, but it cannot explain or retrospectively repair the latter's game outcomes.

### Audit disposition of inherited claims

The current teacher-target fibre and event-tail statements are **proved as written under their stated hypotheses**, after incorporating the preserved R06 restriction `|v|<=R` for the optional all-length endpoint-MSE shortcut. The unrestricted conservative MSE perturbation bound remains valid. A full native gate certificate is **conditional on a named input**: a verified numerical enclosure for the actual accumulation and `tanh` implementation. The captured source does not supply that enclosure. Exact stored-native-state replay under an unchanged deterministic runtime remains available without inventing such a bound.

The principal boundaries are substantive: positive fresh count mass; typed legal-action identity; shared successful-event/header tape; reset and one-event lag semantics; fixed student/feature snapshot; integer no-overflow; and finite or almost-surely finite stopping where required. The joint reward/resource law is essential for hard-budget transport. Separate cost and reward marginals do not suffice. These boundaries are carried into the new constructions below.

## 2. Common notation

There are `B>=1` training rows and `A>=1` actions. A policy head is `z_i=Theta h_i`, where `h_i` includes the bias coordinate and `Theta` has shape `A x d`. Masks and any finite sentinel are fixed. Targets have nonnegative entries and legal support. Natural logarithms are used. Probabilities, losses, features and logits are dimensionless; CPU costs are in one declared unit, normally nanoseconds. Norms are Euclidean/Frobenius unless specified. Exact-real propositions are distinguished from binary32/binary64 execution.

The ten constructions below are new **within the directly scanned 153--156/FRG evidence corpus at the level of the stated equation and consumer**. They are not claims of new general mathematics. PC, amortization, projection, forgetting and teacher transport already exist broadly in the parent; the additions are branch-exact accounting, a spectral training bridge, serialization error margins, a mixture optimization, interval-valued survival, optimal record allocation, source-specific orphan contamination, robust family-conditioned mutation, and a batch allocation construction.

## R01 / J1. Branch-exact PC work elimination

**Contract.** Hidden/value parameters, input/mask/target bytes, dtype, layout and deterministic kernels are fixed during one post-base correction. Policy parameters are disjoint from hidden/value parameters. The candidate's nonpolicy bytes are checked after serialization/load. PC computes the hidden/value snapshot once, then invokes the same policy-head and original loss/autograd operations as P. It invalidates the snapshot at every primary SGD step.

P's captured `_correction` computes hidden features in (a) the baseline full forward; (b) the affine-path construction, if this stage is reached; (c) the candidate full forward, if a serialized candidate reaches evaluation. Let their latter indicators be `I_aff,I_cand in {0,1}`. P therefore performs `1+I_aff+I_cand` hidden forwards and `1+I_cand` value forwards; PC performs one of each. The eliminated work is exactly

`D_work = (I_aff+I_cand) H_work + I_cand V_work`

within this declared computational graph. For an affine hidden layer with input width `d0` and hidden width `h`, each hidden forward executes `B*d0*h` scalar multiplications, `B*h*(d0-1)` reduction additions, `B*h` bias additions and `B*h` ReLU comparisons under the elementary arithmetic model. A completed correction can thus remove `2*B*d0*h` hidden multiplications, plus one value-head evaluation. For the captured `fit156._validate_inputs` feature width `d0=256`, `B=16,h=32`, the two hidden forwards account for 262,144 multiplications. The actual batch/hidden shape must still come from each lane's artifact.

**Proof of gradient substitution.** With hidden tensor `H` fixed, the policy output is the same function `Policy(H,Theta)` in both graphs. Reverse differentiation to `Theta` only traverses that policy/loss subgraph. The predecessor subgraph that produced H has no directed dependence on Theta, so replacing it by the identical tensor preserves its derivative. The same finite-sentinel and indexed-max operations must remain. Equal mathematical gradients alone do not ensure equal floating bytes if the executed head/loss graph changes.

**Cost proposition.** Let measured removable hidden/value costs be `c_H,c_V>=0`; let all new snapshot/validation/retention effects and any remaining execution differences sum to `delta`. On a paired same-branch run,

`C_P-C_PC = (I_aff+I_cand)c_H + I_cand c_V - delta`.

If `delta<=delta_max`, the right side with `delta_max` is a sufficient net-saving lower bound. This follows by partitioning disjoint timed work; nested timers are not added to whole-process CPU. A byte divergence can change future branch indicators, so actual whole-fit timing is still decisive. This construction turns inherited L7 into a branch-sensitive cost target without claiming a measured speedup.

**Consumer.** Add counters for `affine_stage_reached`, `candidate_guard_reached`, actual hidden/value rows, and snapshot overhead to P/PC/Q. Preserve P's head autograd. Diagnose PC/P bytes before attributing Q/PC to algebraic arithmetic.

## R02 / J2. Source-compatible spectral curvature of the head loss

Let row i have target mass `m_i=sum_a p_ia>=0`, fixed legal-mask diagonal `M_i`, and softmax covariance `C_i=diag(pi_i)-pi_i*pi_i^T` computed over the actual finite-sentinel logits. The head CE Hessian quadratic form in direction D is

`D^2 f(Theta)[D,D] = (1/B) sum_i m_i (D h_i)^T M_i C_i M_i (D h_i)`.

For every probability vector, `0 <= C_i <= (1/2) I`. To see the upper bound, row a of C has diagonal `pi_a(1-pi_a)` and off-diagonal absolute sum `pi_a(1-pi_a)`. Every eigenvalue is at most `2*pi_a*(1-pi_a)<=1/2` by the elementary symmetric Gershgorin bound; positivity also follows because C is the variance form. A diagonal zero-one mask cannot increase this bound.

Let `H_m` have row `sqrt(m_i) h_i^T`. Then

`0 <= D^2 f[D,D] <= ||H_m||_2^2/(2B) * ||D||_F^2`.

The last step uses `sum_i m_i||D h_i||^2=||D H_m^T||_F^2 <= ||H_m||_2^2||D||_F^2`. Thus `L_head=||H_m||_2^2/(2B)` is a valid global smoothness constant for this frozen snapshot, including nonunit mass and finite sentinel. A cheaper upper bound is `sum_i m_i||h_i||^2/(2B)`. A value MSE whose value/hidden parameters are frozen is constant in Theta.

**New computational consumer.** Compute the small sample Gram matrix `H_m H_m^T` and its largest eigenvalue or a verified upper bound; use it for a head-step safety radius and a target-stability envelope. This is a different use from parent L4's gradient inner-product identity. It is not a curvature theorem for the full network or nonsmooth hinge.

## R03 / J3. From teacher transport to finite-step student/output error

This fills a specific gap in the attachment: a one-snapshot target-gradient bound alone does not control a training trajectory. A usable control exists for a declared frozen-feature head training consumer.

Assume both runs use the same initial head, same fixed feature/mask rows, same batch schedule, matching target masses on each row, and the same nonnegative step sizes `eta_t>=0`. Their targets are P and Q. Allow a separate, identically applied regularizer `lambda ||Theta||_F^2/2`, `lambda>=0`; this would be a separately registered arm if the parent trainer lacks it. Let `L_t` be J2's batch bound without the regularizer and define

`b_t = (Q_t-P_t)^T H_t/B_t`,

`rho_t = max(|1-eta_t*lambda|, |1-eta_t*(L_t+lambda)|)`.

The target term is affine in Theta, so its gradient difference is the constant b_t. For the common target loss, the gradient-descent map has Jacobian `I-eta Hessian` with eigenvalues in `[1-eta(L_t+lambda),1-eta lambda]`. By integrating that Jacobian along the line segment between two heads,

`D_{t+1} <= rho_t D_t + eta_t ||b_t||_F`,

where `D_t=||Theta_t-Phi_t||_F`. Induction gives

`D_T <= D_0 product_{s=0}^{T-1}rho_s + sum_{t=0}^{T-1} eta_t ||b_t|| product_{s=t+1}^{T-1}rho_s`.

For lambda=0 and `0<=eta_t<=2/L_t`, rho_t<=1, so perturbations accumulate additively rather than the generic exponential smoothness envelope. Positive lambda with steps strictly inside the stable interval gives contraction; it does not prove improved prediction.

**Raw-mass boundary.** Actual stored binary32 target sums can differ across teacher arms even when exact integer-normalized probabilities have mass one. The primary F/M/G experiment retains those original bytes. A controlled J3 shadow must explicitly normalize both teacher rows in its declared precision, or carry the additional state-dependent gradient term `(m_Q-m_P) pi(Theta)`; it must not silently apply the matching-mass theorem to the raw primary fits. Normalizing the shadow is a distinct declared numerical consumer.

**TV and KL inputs.** For normalized target vectors, write `delta_i=TV(p_i,q_i)`. Their difference sums to zero; each positive and negative part has total delta_i, so `||p_i-q_i||_2^2<=2 delta_i^2`. Consequently

`||b_t|| <= (sqrt(2)/B_t) sum_i ||h_i|| delta_i`.

For finite `KL(p_i||q_i)`, the elementary log-sum inequality on the set `{p_i>q_i}` reduces KL to binary KL. Binary KL as a function of its first argument has second derivative `1/[a(1-a)]>=4`, and value/derivative zero at a=b, hence `KL>=2 delta_i^2`. Combining the two inequalities gives `||p_i-q_i||_2<=sqrt(KL(p_i||q_i))`. This supplies a self-contained KL version of the same b_t bound. Infinite KL gives no finite KL certificate; the TV bound still applies.

Insert attachment T5's sharper actual completion-fibre norm whenever the teachers share a logical prefix. A parameter-rounding disturbance `e_t` with independently valid radius adds `||e_t||` to the recurrence. Ordinary floating runs without such radii are finite implementation checks, not exact theorem instances.

**Output/decision consumer.** At a fixed new feature h*, `||Delta z||_infinity<=||h*|| D_T`; the softmax Jacobian gives `||Delta pi||_2 <= ||h*|| D_T/2`. If a reference head has unique largest legal logit with margin `gap>2||h*||D_T`, the direct-policy argmax is preserved, because each competing logit difference can change by at most twice the coordinate bound. This certifies that direct decoder only. MCTS decisions need their own search-prefix/STOP margin contract; hidden-feature changes need an additional bound.

**Small executable experiment.** Fit an additional frozen-head shadow model for each selected lane using the same teacher targets. Record the exact-real bound evaluated on the fixed feature snapshots and the actual binary64 difference. This bridges labels to parameters and decisions at low cost, while the existing full-network 48-step fits remain the empirical learning experiment.

## R04 / J4. Serialization-aware projected correction

Parent L6 supplies the metric-projected direction. This construction adds the missing saved-byte perturbation to its descent margin.

Let f be J2's smooth base loss, g=grad f(Theta), M positive definite, `a=g^T M^{-1}g>0`, and a projected direction d satisfy `g^T d<=-gamma*a`, gamma>0. For `alpha>=0` and `r>=0`, suppose the actual serialized/load head is `Theta_hat=Theta+alpha d+e`, `||e||<=r`. Smoothness yields

`f(Theta_hat)-f(Theta) <= -alpha gamma a + ||g|| r + (L/2)(alpha||d||+r)^2 = U(alpha,r)`.

This is obtained by applying `f(Theta+s)<=f(Theta)+g^T s+(L/2)||s||^2` to `s=alpha d+e`, then Cauchy--Schwarz and the triangle inequality. Therefore `U<=0` is sufficient for base nonincrease. For r=0, `0<=alpha<=2 gamma a/(L||d||^2)` is safe, and `alpha=gamma a/(L||d||^2)` guarantees decrease at least `gamma^2 a^2/(2L||d||^2)` when L>0 and d nonzero.

A target change alters g; its contribution must be included through the actual gradient or a separate error radius. If g=0, d=0, L=0, or the finite mask/hinge boundary is active, use explicit branches, not division by a small placeholder. The source's nonsmooth hinge still needs its right-derivative/envelope test. The existing actual serialized float32 base-and-hinge guard remains authoritative for the computational function.

**Consumer.** Record measured roundtrip head error r and U as a diagnostic, and use the robust bound only if its source precision/enclosure contract is met. A candidate that fails due to quantization can be mutated to a larger-margin direction or a representable step. This identifies when improving the direction, rather than loosening the acceptance tolerance, can rescue a failed correction.

## R05 / J5. Gradient-aware convex teacher mixture

For K teacher target matrices P_j at the same roots/features and normalized legal support, choose `w_j>=0`, sum w=1, and `P_w=sum_j w_j P_j`. Relative to a declared reference target R, the head-gradient discrepancy is

`B(w)=(P_w-R)^T H/B = sum_j w_j B_j`, where `B_j=(P_j-R)^T H/B`.

Thus `||B(w)||_F^2 = w^T G w`, `G_jk=<B_j,B_k>`. G is positive semidefinite because `v^T G v=||sum v_j B_j||^2>=0`. A convex quadratic program over the simplex, optionally with `sum w_j c_j<=C`, finds the smallest target-induced gradient disturbance among those mixtures for the fixed student snapshot. It can strictly improve on every single teacher when errors cancel: B_1=v, B_2=-v and w=(1/2,1/2) gives zero discrepancy.

This is a constructive rescue of useful components from online-memory failures. It does not assume teacher count differences are true-Q errors; R must be named, for example a separately computed high-budget reference. Mixture coefficients must be fit on train/calibration roots and frozen before test. A reference constructed from the evaluation target itself would leak information. A mixture's generation cost includes every teacher actually queried, not the weighted average cost unless teachers are sampled instead of all queried.

**Consumer.** Add a separately registered teacher-mix arm only after primary F/M/G data exist; compare its whole teacher cost and fresh heldout student loss. J3 supplies a conditional stability certificate relative to the named reference. The primary M->F comparison remains unchanged.

## R06 / J6. Robust lifetime binding with uncertain survival

Extend parent L8's point forecasts to independently justified rectangular intervals `r_t in [r_t^-,r_t^+]` for net one-step benefit and `a_t in [a_t^-,a_t^+] subset [0,1]` for survival. Let acquisition/destruction overhead be `B in [B^-,B^+]`, B^- >=0. These intervals can be physical bounds or separately calibrated uncertainty sets; empirical min/max alone does not establish future coverage.

Define backward recurrences with zero terminal values:

`V_t^- = max(0, r_t^- + a_t^- V_{t+1}^-)`,

`V_t^+ = max(0, r_t^+ + a_t^+ V_{t+1}^+)`.

Then every point-model optimal retention value V_t in the rectangle lies in `[V_t^-,V_t^+]`. Proof: all values are nonnegative; multiplication is monotone for nonnegative operands; apply induction and monotonicity of max. The lower recurrence is also the guaranteed value of robust dynamic programming in the rectangular adversary model, because the adversary can select the lower endpoints at each retained stage. Coupled forecast constraints require their actual joint uncertainty set.

Hence `V_0^- > B^+` certifies positive value for acquisition in that model; `V_0^+ < B^-` certifies that its best allowed point-model value cannot recover setup. Otherwise defer, collect information, or use a declared fallback. This does not make n2 beneficial, and it never uses a future realized saving to choose a past action.

For a guaranteed horizon n and no early eviction, simpler lower per-query saving ell and residual excess eps give the inherited sufficient threshold `n(ell-eps)>B^+`. The interval Bellman extension adds uncertain survival and a meaningful abstention region; it is not the old threshold renamed.

**Consumer.** A lifetime API supplies guaranteed remaining calls or an explicit unknown value. Feed per-family calibration intervals to a frozen decision rule; record which interval or future-coverage assumption supports each decision.

## R07 / J7. Optimal anisotropic allocation of replay trace records

Attachment M14 bounds score uncertainty by `sum_k C_k B lambda_k^{L_k}/2`. Set `a_k=C_k B/2>=0`; retain L_k successful-event records in independent per-channel replay streams. The error bound is `E(L)=sum_k a_k lambda_k^{L_k}`, `0<=lambda_k<1`. This concerns replay/audit compression; the production controller already stores two f64 values, so replacing them by histories would not save controller memory.

Require `epsilon>0`, or handle the zero-error case explicitly: if any `a_k>0` has `0<lambda_k<1`, no finite allocation attains error zero; channels with `a_k=0` cost nothing and a positive channel with `lambda_k=0` needs one event. Suppose each retained scalar event record has equal unit cost. The marginal reduction from increasing L_k to L_k+1 is

`Delta_k(L_k)=a_k(1-lambda_k)lambda_k^{L_k}`,

which is nonincreasing with L_k. Greedily take the currently largest marginal until E<=epsilon. This uses the **minimum total number of records** among all integer allocations satisfying the bound.

**Proof.** For any fixed total K, all candidate marginal reductions form decreasing sequences, one per channel. The K largest values from their union automatically form a prefix of every channel's sequence (ties can be broken consistently). Every legal allocation selects K prefix values, so no allocation has larger total reduction than those K largest values. The greedy merge obtains exactly them. Therefore it minimizes error for each K; the first K crossing epsilon is the smallest feasible record count. a=0 and lambda=0 are immediate zero/one-step cases.

Unequal record sizes or shared storage of both channels change the objective and invalidate this greedy proof. Use dynamic programming or the correctly shared max-length objective there. Numeric evaluation of powers needs outward error handling for a native certificate; the exact rational version is checked separately.

**Consumer.** Compute candidate per-channel window lengths from actual gate sensitivity, replacing the attachment's equal-error allocation with an optimal unit-record allocation. Keep full native checkpoint fallback for uncertified margins and preserve event clocks/reset semantics.

## R08 / J8. Quantified PUCT contamination from orphaned reservations

Use a coherent snapshot of plain PUCT, VvisitOnly with `virtual_value=0`, no exact-terminal/FPU/Quartz override, and no counter overflow. Both snapshots use the same fixed visible edge set; all sums below run over exactly that set. Let edge a have committed reward sum W_a, effective count `k_a=n_a+o_a`, parent effective count `T=N_parent+sum_a o_a`, nonnegative prior/noise combination p_a, and c>=0. For k_a>=1 the exact-real score is

`S_a=W_a/k_a + c p_a sqrt(T)/(1+k_a)`.

If orphan counts m_a>=0 contaminate the edges, put M=sum m_a. The corrupted score is

`S'_a=W_a/(k_a+m_a)+c p_a sqrt(T+M)/(1+k_a+m_a)`.

Both denominator **and parent numerator** change. Omitting the parent effect would misstate the captured `select_core`, which forms `n_parent_eff=n_total+vl_sum`. The exact signed difference is obtained by subtraction. A safe absolute bound is

`E_a=|W_a| m_a/[k_a(k_a+m_a)]`

` + c p_a { (sqrt(T+M)-sqrt(T))/(1+k_a+m_a)`

`           + sqrt(T) m_a/[(1+k_a)(1+k_a+m_a)] }`.

It follows by splitting the exploration difference into an increased numerator term and a decreased denominator term, then applying the triangle inequality. The sqrt difference can be stably computed as `M/(sqrt(T+M)+sqrt(T))` unless both are zero, when it is zero. For k_a=0, W_a=0 in the source snapshot; handle its exploitation term separately as zero.

If the clean winning edge a has `S_a-S_b>E_a+E_b` for every competitor b, the corrupted snapshot chooses the same unique winner. A failed margin only means the certificate is silent. These exact-real equations need rounding allowances for native f32 score comparisons and do not certify a concurrent noncoherent read.

**Consumer.** The correctness fix cancels an unadmitted reservation without committing N/W/M2. The new diagnostic quantifies which recorded score margins were endangered. It is separate from serial Origin156 performance. A complete cancellation test must verify both ownership sums and physical-credit conservation; passing one invariant cannot replace the other.

## R09 / J9. Family-robust mutation allocation

For one declared utility namespace, let candidate j's unknown gain in family f lie in `[L_fj,U_fj]`. Use the same source/rule/resource/estimator identity for each gain, and let x be a candidate-sampling distribution. Under the rectangular gain uncertainty set,

`min_g sum_j x_j g_fj = sum_j x_j L_fj`.

The identity follows because x_j>=0 and the adversary attains the minimum at every lower endpoint. Therefore the linear program

`maximize t subject to x>=0, sum x=1, sum_j x_j L_fj >= t for every f`

`and, if appropriate, sum_j x_j c_j <= C`

maximizes the certified worst-family expected gain among feasible mixtures. A baseline candidate with identically zero gain supplies feasible t=0 if it satisfies the budget. This is a robust-design theorem conditional on valid lower bounds, not a statistical confidence claim about the current tiny panels.

Example: gains lower matrix `[[2,0],[0,2]]` has single-candidate worst-family gain 0, but x=(1/2,1/2) yields 1 in both families. The optimality proof is `min(2x,2(1-x))<=1` with equality at 1/2. This permits heterogeneous mutation diversity without assuming one engine/game's winner generalizes.

**Consumer.** Upgrade MathHarness by retaining per-family/per-namespace evidence and using robust allocation as an explicit optional proposal layer. Cost, heldout learning and strength remain separate. Alias/duplicate evidence contributes once. Existing family-completion intervals are finite outcome bounds; future-gain lower confidence bounds require a separate sampling model. One can still use them for a clearly named finite-panel mixture calculation and freeze the next exploration proposal prospectively.

## R10 / J10. Batch teacher computation allocation under a gradient budget

Consider B declared fixed roots with fixed student features h_i. Root i has a declared full logical teacher horizon N_i^*>=1 and is stopped at integer N_i in `[1,N_i^*]`. Assume its shorter run is a prefix of the same complete logical teacher tape. Applying the attachment's completion identity with `m_i=N_i^*-N_i` gives

`||p_i(N_i^*)-p_i(N_i)||_2 <= sqrt(2)(1-N_i/N_i^*)`.

Thus the batch head-gradient disturbance is bounded by

`E(N)=sum_i a_i(1-N_i/N_i^*)`, `a_i=sqrt(2)||h_i||/B`.

This uses a target-independent worst-case coefficient, so it does not inspect future actual target outcomes. It can be tightened later by certified prefix coefficients without changing the original contract.

Suppose one logical backup at root i has a known constant declared cost c_i>0 and setup is separately charged. Minimize `sum_i c_i N_i` subject to E(N)<=epsilon and the horizon bounds. Each additional backup reduces the error budget by the constant `a_i/N_i^*`. For the **continuous relaxation**, sort roots by benefit/cost `(a_i/N_i^*)/c_i`, fill each to its cap, and stop at the one fractional root. An exchange proof establishes optimality: moving a small equal amount of cost from a lower to a higher ratio cannot worsen the achieved error reduction. Since there is one coupling inequality, at most one root is fractional in this constructed optimum.

Rounding that single N_i upward gives a feasible integer plan with excess cost < c_i <= max c_i over the continuous lower bound. With equal costs c_i=c, unit-backup greedy is exactly integer optimal because it selects the largest constant marginal benefits. With heterogeneous costs, ratio-greedy is not asserted integer optimal; use a small covering-knapsack solver if that distinction matters.

This is a concrete allocation algorithm that converts a student-gradient tolerance into paid teacher work. It does not prove that target fidelity is the ideal training goal or that the model's strength improves. Real CPU costs vary with cache/search history, so this is directly executable only under the stated per-backup cost model; actual wall/CPU results use measured whole costs. Full logical horizons, zero-visit exceptions, shared-prefix failures, and the original root-decision acceptance remain explicit.

## 3. Implementation handoff and bounded verification

Primary implementation recommendation: keep F/M/G teachers, common F deployment and P/PC/Q fits as the contracted experiment. Use J1/J2/J4 diagnostics on those actual consumers. Add J3's frozen-head shadow check as a small mathematically controlled training experiment; it supplies the narrow finite-step theory claim. J5--J7/J9/J10 are independently defined mutation candidates, eligible for calibrated small trials or reserve status with reason. J8 informs the separate async correctness patch.

The companion `verify_theory157.py` performs manifest hashes, exact small allocation enumerations, softmax curvature/finite-step stability checks, serialization-bound checks, target-mixture cancellation, robust Bellman interval enumeration, exact rational trace allocation, orphan-score arithmetic, robust family mixture enumeration, and continuous/integer teacher allocation witnesses. These are discriminating finite controls. Universal claims above rest on their stated derivations.

The Wolfram evaluator returned the symbolic checks `r <= epsilon*(n+r)`, `epsilon`, the geometric sum `b*(lambda^s-1)/(lambda-1)`, and the binary CE Hessian `exp(a+b)/(exp(a)+exp(b))^2`. Its general semantic-context result contained no useful topical source and is not mathematical evidence for these proofs.

### Restrictions that must remain visible

1. Frozen-head stability does not cover unrestricted full-network SGD, momentum, Adam, changing masks, or hidden-dependent batch statistics.
2. PC's exact graph-substitution claim needs native shape/layout/kernel checks; mathematical equality alone does not certify bytes.
3. A saved-model observed loss guard certifies that finite evaluation, not population learning or strength.
4. Robust interval policies need valid coverage/physical bounds. Repeated old observations cannot create independent new evidence.
5. The gate's current native `tanh` accuracy bridge remains open unless supplied by a verified evaluator or bypassed through exact replay.
6. Offline teacher-only revival preserves the online-memory failure. Source/runtime receipts determine what actually ran.

### Next minimal actions after this research unit

Use fresh Origin157 evidence to decide whether M->F deserves a larger independent root cluster campaign. If PC/P final bytes agree and PC saves complete fit CPU, adopt the cache substitution without duplicating strength games for identical models. If Q differs, retain it as a separate numerical algorithm and localize the first divergence. If M->F does not improve the fresh panel, retain the measured costs and use J5/J10 only as separately registered new experiments; do not retrospectively rename the primary comparison.

## Independent focused-review correction record

The `repo_audit` agent independently reconstructed J1--J10 from the raw memo/source and requested explicit endpoint/domain conditions. Applied locally: `eta_t>=0` in J3; `alpha>=0,r>=0` in J4; positive epsilon or explicit finite-infeasibility handling in J7; same visible-edge set and zero virtual-value under VvisitOnly in J8. These restrictions make the quantifiers explicit and do not change the selected primary experiments. The raw preclarification memo SHA was `236f6289cfe0192a68187a63e5600334a04f6d15dd44ac0fc7cce47f7e4a1efe`. The parent owns publication and the independent-review receipt. Mathbox `proof-audit` was actually read/applied for the inherited targeted proof audit; its review protocol, exceptional cases and exact native/source boundary informed this memo.
