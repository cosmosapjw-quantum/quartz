# PROOF_AUDIT151 — independent bounded audit of R05 revision 1

## Normalized claim and primary verdict

**Normalized claim.** P1–P9 assert finite-state replay/probability identities, conditional squared-risk and pointwise-loss identities, a signed same-state label correction, a protected descent/acceptance bound, a covariance-optimal scalar estimator, a priced-computation bound, finite-kernel KL contraction, and a scalar minimax interval identity. None is a theorem of population generalization, stronger game play, improved training variance, or end-to-end speedup.

**Primary verdict: correct only after a stated restriction.**

The main algebra in P1–P5, P8 and P9 is correct in the stated mathematical scope. The positive-definite covariance optimization in P6 is correct, but its separate unqualified sentence “Perfectly correlated teachers provide no variance reduction” is false for unrestricted affine weights and unequal marginal scales. P7's lower bound requires a nonnegative computation price. These local restrictions do not invalidate the signed-correction/protected-trial construction, and do not require a new proof route. This audit does not certify any implementation or experimental outcome.

The verdict applies to the raw revision identified below, before any proposed restrictions. A later revision must retain that distinction; the present report is not a retroactive pass of modified prose.

## Exact provenance and scope

- Auditor: isolated delegated agent /root/proof_check151; no recursive delegation; independent reconstruction from raw R05. The author’s evidence label was observed as source metadata and was not adopted as the verdict.
- Authoritative source: /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/R05.md
- Git commit: 6edaab609538e7274e78d9f8ad86584f1bbbfeae
- Raw source SHA-256: ba4d928f52a67ec8a8179806d30a85f1a1f09cc28aedcf8963a65bf1881b7de6
- The worktree source hash and the committed git-show blob hash agree. Observed HEAD at initial read was the stated commit.
- Supporting context read: repository AGENTS.md, R03.md and R04.md from the same project. R05, not an independently numbered proposition in another document, is the audited target.
- No .mathbox directory existed in the audited worktree. No ledger was modified.
- Method: Mathbox proof-audit plus relevant general-logic, sign, computation-domain and external-leaf obligations. Algebra was reconstructed; small numerical examples were used only as checks. No manuscript/source edits were made.
- Scope excludes code inspection, native certificate validity, replay implementation, neural architecture implementation, full experiment receipts, literature novelty, game strength and cost calibration.
- The local search for recorded qualifications was bounded to the current Origin151 research-document directory, including R03/R04. No exhaustive historical failure-log audit is claimed.

## Claim cards and dependency graph

Common types: real dimensionless labels/rewards; scalar value labels in [-1,1]; normalized finite categorical policy targets on one shared legal support; fixed row weights; deterministic predictions under fixed input, encoder, context and RNG conventions. Parameter gradients use the ordinary Euclidean inner product. CE is finite at the evaluation point, as for finite legal softmax logits. No derivative is asserted at an undefined or nondifferentiable point.

| Claim | Quantified objects and conclusion | Necessary domain / exceptions |
|---|---|---|
| P1 | Fixed initial native state and legal typed transcript give identical replay states; the alias lift preserves each dense probability and total mass. | Same deterministic transition and encoder; identical rules/history/version. Finite nonempty legal support for a probability distribution; terminal support is explicitly bypassed. |
| P2 | Square-integrable Y and B=f(H) give the conditional-variance risk identity. | Measurable projection; finite second moment. No finite-network learnability conclusion. |
| P3 | A finite same-input group with fixed nonnegative weights, W>0, has weighted CE equality and MSE equality up to a target-only constant; gradients agree where defined. | Same prediction function, mask, alias representation and context; finite CE; differentiability for ordinary gradients. |
| P4 | Frozen normalized exact/empirical targets on the same row give the displayed signed value and policy gradients and exact zero when labels agree. | Same state/player/history/mask/weights and label provenance. Signed contrast need not be bounded below. |
| P5 | Project/cap a against g; d=g+lambda b obeys alignment/norm bounds, the smooth-segment decrease bound, and independently the finite-trial acceptance bound. | Declared kappa=1 and lambda>=0; generic cap requires kappa>=0. Smooth branch needs Lipschitz gradient on the entire segment. Finite branch uses the same fixed R and satisfied finite comparisons. |
| P6 | Known SPD Sigma and deterministic affine weights summing to one give the stated unique minimum-variance estimator. | SPD, fixed known covariance, unbiased errors. Simplex constraint changes the problem if the affine optimum has a negative entry. Singular perfect-correlation boundary is outside the inverse formula. |
| P7 | Lower benefit bound L_c and upper expected-time bound U_c imply VOC>=L_c-lambda_c U_c. | Conditional quantities must use the same h,c; expectations finite; lambda_c>=0 is required. |
| P8 | A finite time-homogeneous stochastic kernel K with pi K=pi contracts D(mu||pi). | Probability distributions; fixed K and invariant pi. Use extended-real KL, or mu absolutely continuous with respect to pi for a finite-valued inequality. |
| P9 | For finite real l<=u, sup over the interval of squared distance is (abs(v-m)+r)^2, minimized uniquely by v=m. | The interval is the declared uncertainty set. Its relation to true game-theoretic value is a separate assumption, not established by engine agreement. |

Dependency graph, with leaf kinds:

- P1 replay <- deterministic native transition/encoder conventions [assumptions] + induction [internal proof].
- P1 alias lift <- finite legal typed set and alias map [definitions] + sum over each fiber [internal proof].
- P2 <- B=f(H), Y in L2 [assumptions] + conditional expectation/tower/orthogonality [elementary mathematical identities].
- P3 <- fixed same-input predictions and targets [assumptions] + CE linearity and square expansion [internal proof].
- P4 <- fixed paired rows and normalized targets [assumptions] + value expansion and legal softmax normalization [internal proof]. It does not depend on P3 aggregation.
- P5 projection <- g,a and nonnegative cap [definitions/assumptions] + inner-product algebra [internal proof].
- P5 smooth branch <- projection bounds + segment Lipschitz gradient [conditional assumption] + integral remainder [internal proof].
- P5 finite branch <- actual baseline/trial inequalities [algorithmic predicates] + transitivity [internal proof]. It does not depend on smoothness or on the projection proof.
- P6 <- unbiased scalar errors and SPD covariance [assumptions] + covariance bilinearity and constrained quadratic minimization [internal proof].
- P7 <- benefit/time bounds and nonnegative price [assumptions] + order preservation [internal proof].
- P8 <- finite stochastic K and invariant pi [assumptions] + log-sum inequality [standard elementary inequality, reconstructed below].
- P9 <- fixed real interval [definition] + convexity/endpoint distance [internal proof].
- Computational map arrows in R05 are verification obligations, not existing evidence for implementation. No circular mathematical dependency was found.

## Obligation matrix

Statuses refer to exact subclaims, not to a wholesale implementation approval.

| ID | Obligation | Status | Finding / required restriction |
|---|---|---|---|
| P1.1 | Typed replay preserves all native states and encoder bytes. | passed | Induction is valid with the stated deterministic encoder/context. A dense action ID alone is not a typed move. |
| P1.2 | Alias normalization and dense pushforward are correct. | passed | Each nonempty fiber sums to its dense softmax mass. Zero-alias IDs are excluded; terminal support has no distribution. |
| P1.3 | Rejected calls mutate no state; terminal calls use no NN. | not addressed | These are implementation obligations, not consequences of the replay induction. Native regression evidence is still needed. |
| P2.1 | Risk decomposition, sign and finite expectation. | passed | The cross term is zero conditioned on H; square integrability makes all terms finite. “Sufficient” is stronger than needed for this identity. |
| P3.1 | CE and MSE target-averaging identities. | passed | CE equality is exact; MSE equality includes the displayed target-only constant. |
| P3.2 | Full parameter gradients agree. | passed | Differentiate the equality at points where the common parameterized prediction has derivatives; use identical weights and normalizations. |
| P3.3 | New measured SGD variance or generic NN7 aggregation benefit. | out of scope | R05 correctly excludes those conclusions and explicitly identifies BatchNorm composition as a failure mode. |
| P4.1 | Value correction coefficient and sign. | passed | Gradient coefficient is 2(z_e-z_x), not its negative. |
| P4.2 | Policy logit gradient and normalizer cancellation. | passed | The derivative is p_e-p_x because both targets sum to one on the same support. |
| P4.3 | Zero-label-difference and row-distribution interpretation. | passed | Identical targets give identically zero contrast. This cancels common loss terms; it does not erase dependence on chosen auxiliary states or their parameter Jacobians. |
| P4.4 | Exact/native certificate semantics and frozen provenance. | not addressed | A label named “exact” is not certified by this algebra; input records/implementation must establish the native certificate. |
| P5.1 | Projection alignment and norm cap. | passed | Exact real arithmetic with declared kappa=1; g=0 and b0=0 branches are explicitly covered. |
| P5.2 | Smooth finite-step bound. | conditional | Valid only on the full update segment with L-Lipschitz gradient. The strict-step formula uses L>0; if L=0, use the displayed decrease inequality directly. ReLU crossings are correctly excluded from blanket smoothness. |
| P5.3 | Finite-trial bound independent of smoothness. | passed | Direct transitivity yields eps_B+eps_C per accepted/fallback step. A fixed R across steps gives the stated n-step sum. |
| P5.4 | Floating-point comparisons, objective receipts and exact no-aux fallback. | not addressed | Need implementation checks for identical root objective, finite losses/NaN rejection, actual optimizer state and costs. The mathematical acceptance identity cannot certify these. |
| P6.1 | SPD affine minimum-variance formula. | passed | SPD gives strict convexity and a positive denominator; formula and variance are correct. |
| P6.2 | Simplex validity of an affine solution. | passed | Negative affine weights require a constrained solve for general probability-label validity. Bounded value-label validity must also be respected if the proposal is implemented. |
| P6.3 | Unqualified perfect-correlation sentence. | failed | Unequal-scale positively perfectly correlated errors admit cancellation with signed affine weights. Restrict to identical errors, or to nonnegative simplex weights with “cannot beat the best marginal variance.” |
| P7.1 | Price-bound direction and sufficient positive-VOC condition. | conditional | Requires explicit lambda_c>=0. It is not valid for a negative price. |
| P7.2 | NN saving versus total-time claim. | conditional | The overhead formula is accounting-correct if r_N is the ratio of comparable NN times, or equal per-call timing is justified. Call-count ratio alone is not wall-time ratio. Same-root cost measurement is still empirical. |
| P8.1 | Finite fixed-kernel KL contraction. | passed | Invariance and log-sum suffice; detailed balance, reversibility and strict positivity are unnecessary with extended-real KL. |
| P8.2 | Chosen augmented state really is Markov/sufficient and finite. | conditional | R05 correctly frames this as a modeling construction and does not prove finite feature sufficiency. If used computationally, transition closure and state scope must be supplied. |
| P8.3 | Global physical free energy or thermodynamic advantage. | out of scope | Explicitly not asserted. |
| P9.1 | Interval worst-case loss, minimizer and residual radius. | passed | Endpoint identity includes r=0 and all real v; r^2 is the minimax loss over the declared set. |
| P9.2 | Engine hull contains true value; contradictory verdict means draw. | out of scope | R05 correctly refuses these inferences. Set uncertainty is not a calibrated truth-coverage result. |

## Decisive reconstruction and counterexamples

### P3: pointwise objective and full-gradient identity

Let p=p_theta(x), v=v_theta(x). The policy difference is
sum_i w_i CE(q_i,p) - W CE(qbar,p)
= -sum_a [sum_i w_i q_ia - W qbar_a] log p_a = 0.

For values, write v-z_i=(v-zbar)+(zbar-z_i). The mixed sum vanishes because sum_i w_i(zbar-z_i)=0. The remainder sum_i w_i(z_i-zbar)^2 depends only on frozen targets and weights. Hence the parameter gradients agree wherever differentiable, including through a shared policy/value trunk. This is equality of a fixed full objective up to a constant, not an iid or variance-reduction theorem.

If aggregation changes batch-dependent predictions, masks, target pushes, group weights or regularization semantics, that new computation is outside the claim. Exact mathematical equality also does not mean bit-identical floating-point accumulation.

### P4: signed target correction

The value difference is (v-z_x)^2-(v-z_e)^2=2(z_e-z_x)v+z_x^2-z_e^2. Its parameter gradient is 2(z_e-z_x) grad v.

For legal logits l_a with p_a=exp(l_a)/sum_b exp(l_b), CE(q,p)=-q·l+logsumexp(l) when sum q=1. Subtracting the two normalized targets gives Delta_policy=(p_e-p_x)·l, so grad_l Delta_policy=p_e-p_x and grad_theta Delta_policy=J_l^T(p_e-p_x). The state row, normalizer and value-square curvature are common and cancel.

This is a paired label contrast on auxiliary states. It is literal replacement of a term inside R only if R actually contains the corresponding empirical term with the same coefficient. Without that extra condition, R+lambda Delta is root loss plus an auxiliary contrast; it still depends on auxiliary-state selection and shared parameters. R05 does not claim an equality with a globally relabeled root dataset, and that stronger interpretation must not be introduced in coding/reporting.

With two actions, p_x=(1,0), p_e=(0,1), the policy contrast is l_2-l_1 and is unbounded below as l_1-l_2 grows. The source explicitly recognizes this; the audit agrees.

### P5: finite bound and exact branch distinction

If g·a<0, the projection removes exactly (g·a)/||g||^2 times g, leaving g·b0=0. If g·a>=0, b0=a. The nonnegative cap gives g·b>=0 and ||b||<=kappa||g||. Thus g·d>=||g||^2 and ||d||<=(1+lambda kappa)||g||.

The segment Lipschitz-gradient remainder is at most L eta^2 ||d||^2/2. Substitution yields the stated smooth bound. Smoothness is a named conditional input, not established for the ReLU model.

For the implemented finite-trial mechanism, the only load-bearing mathematical statements are
R(theta_B)<=R(theta)+eps_B and R(theta_next)<=R(theta_B)+eps_C.
Their sum gives the claimed guarantee. No smoothness, convexity, gradient approximation, or successful corrected trial is needed for this implication. If the actual objective or data change between evaluations, or a nonfinite loss passes the acceptance branch, these premises are missing. The n-step drift uses one fixed objective and fixed tolerances; with varying tolerances the bound is their sum.

The guarantee compares trials from current corrected parameters, not a separately trained baseline trajectory. Empty-aux identity with baseline training additionally concerns optimizer state and control flow, which were not audited.

### P6: exact smallest boundary counterexample

Take Z equally likely to be -1/4 or +1/4, with true scalar target zero. Let epsilon_1=Z and epsilon_2=2Z. Both teachers are unbiased, their values lie in [-1,1], and Corr(epsilon_1,epsilon_2)=+1. Their covariance is
Sigma=(1/16) [[1,2],[2,4]].

The fixed affine weights w=(2,-1) sum to one and give w^T epsilon=0 identically, hence pooled variance zero, while individual variances are 1/16 and 1/4. This refutes the unqualified perfect-correlation sentence when signed weights remain admissible.

This Sigma is singular. Therefore the counterexample does not refute the SPD inverse-covariance formula. It exposes the unqualified extension to a boundary case outside that formula. The cheapest correction is a scope restriction: identical errors give no reduction; for positive perfect correlation and nonnegative simplex weights, the pooled variance cannot improve on the best individual variance. No pseudoinverse theorem or new singular-covariance algorithm is admitted by this audit.

For a genuinely SPD example Sigma=(1/16)[[1,1.5],[1.5,4]], the affine optimum is (1.25,-0.25), illustrating why the simplex qualification matters.

### P7: sign restriction

Write B=E[V_after-V_stop|h,c] and C=E[T_total|h,c]. From B>=L_c and C<=U_c, multiplying the second inequality by -lambda_c gives the required lower bound only for lambda_c>=0.

A negative-price counterexample: lambda_c=-1, B=L_c=0, C=1 and U_c=2. Then VOC=1 but the asserted lower bound is 2. The declared reward/second units do not by themselves establish the sign. An economically nonnegative price convention suffices and should be explicit.

The NN-overhead comparison additionally uses comparable baseline NN time. Different trajectories, batching or per-call costs prevent inference from call counts alone.

### P8: exact KL hypothesis

For each destination j, apply log-sum to a_i=mu_i K_ij and b_i=pi_i K_ij. Summing over j yields
D(mu K || pi K) <= sum_ij mu_i K_ij log(mu_i/pi_i) = D(mu||pi),
because each row of K sums to one. Invariance pi K=pi yields the stated conclusion.

Use the usual zero-mass conventions. If mu has mass where pi=0, the right-hand side is infinite and the extended-real inequality remains valid but may be uninformative. For a finite-valued statement require mu<<pi. Reversibility is not needed; strict decrease is not guaranteed. A deterministic permutation can preserve KL. Time-varying pi or K is not covered by this fixed-reference contraction.

### P9: uncertainty-set interpretation

For m=(l+u)/2 and r=(u-l)/2, the endpoint distances are |v-m+r| and |v-m-r|. Their maximum is |v-m|+r. Squaring proves the identity; the minimum over v is attained at m and equals r^2, including r=0.

For [-1,+1], m=0 and minimax loss=1. This is a robust prediction against a declared referee set. It is neither a proven draw nor a probabilistic estimate that the true value is zero. A finite collection of engine judgments does not establish truth containment, and the source explicitly preserves that boundary.

## Source/computation checks and commands

Provenance commands executed on device edd1b263-56a0-4391-8a2a-677dd00eabf5:

- git -C /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204 rev-parse HEAD
- git -C /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204 show 6edaab609538e7274e78d9f8ad86584f1bbbfeae:docs/research/quartz_origin151_state_learning_20261204/R05.md | sha256sum
- Bounded rg search for covariance/price/R05 qualifications in the current Origin151 research-document directory.
- Numerical checks used /home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python, NumPy float64, seed 151. The worktree's ./venv/bin/python was absent; no packages were installed. Initial read/hash used system Python only for pathlib/hashlib/subprocess before the shared environment path was supplied.

Finite check definition: five four-action Dirichlet target rows with weights [0.1,0.3,0.2,0.15,0.25], fixed random logits/value labels, centered finite differences h=1e-6 for P4; a six-dimensional SPD quadratic for P5; the explicit two-teacher covariance matrices above; K=[[0.8,0.2],[0.3,0.7]], pi=[0.6,0.4], mu=[0.9,0.1] for P8; 47 scalar predictions from -1.7 to 1.7 and interval [-0.7,0.4] for P9.

| Check | Observed result | Meaning |
|---|---:|---|
| P3 objective identity residual | 4.440892098500626e-16 | Float64 spot check; constant included. |
| P3 policy-gradient residual | 5.551115123125783e-17 | Float64 spot check of the same normalized weighted objective. |
| P4 logit centered-FD residual | 2.83579049131788e-10 | Consistent with the analytic sign and coefficient at h=1e-6. |
| P4 value centered-FD residual | 2.204902926905561e-12 | Consistent with 2(z_e-z_x). |
| P5 numerical g·b | -1.582067810090848e-15 | Roundoff about the exact zero projection; literal floating nonnegativity is not automatic. |
| P5 ||b||/||g|| | 0.16583593256622498 | Below declared cap. |
| P5 quadratic smooth-bound slack | 3.0272940020294445 | Sample satisfies the upper bound. |
| P6 SPD minimum eigenvalue | 0.023667478527522337 | Affine negative-weight example is genuinely SPD. |
| P6 perfect-correlation pooled variance | 0.0 | Exact elementary counterexample, also evaluated numerically. |
| P8 invariant residual | 5.551115123125783e-17 | Numerical fixed-point check. |
| P8 KL before / after | 0.22628916118535888 / 0.04985675617422358 | One nontrivial contraction example. |
| P9 endpoint-identity residual | 1.7763568394002505e-15 | Finite-grid check, not exhaustive proof. |

No native implementation PASS is claimed. These samples neither establish universal theorems nor supply empirical game-performance evidence. The universal conclusions above rest on the reconstructed algebra and their hypotheses. No external literature leaf is needed to close this bounded elementary proof audit.

## Exact remaining gap, strongest safe statement and next check

1. Restrict P6's perfect-correlation sentence as stated above. Keep the SPD formula and its simplex caveat unchanged.
2. State lambda_c>=0 in P7. Define r_N as comparable NN-time ratio when using the explicit timing equation; otherwise call-count savings remain diagnostic.
3. Preserve the proof/implementation boundary for P1, P4 and P5. The next implementation checks should establish same-row frozen targets and masks, matching full-root loss receipts, finite-value acceptance, exact no-aux baseline fallback, and typed replay/alias/terminal behavior.
4. Do not add a literal replacement-of-R claim, population guarantee, independent-teacher count, universal KL Lyapunov function, or certified-draw interpretation.
5. Coding can proceed for the admitted finite signed-correction arm under these restrictions. P6 remains an unimplemented pooling proposal; its boundary correction does not block P4/P5 coding.

The strongest safe mathematical statement is the collection of these pointwise identities and conditional finite bounds with the listed domain restrictions. Their successful implementation and any practical improvement remain separate, testable obligations.

## Review integrity

This report is an independent bounded reconstruction, not a fresh theorem-development attempt. It contains no new proof route to rescue a failed claim, no change to conventions, no edits to source/manuscript, and no approval of uninspected code. The raw R05 verdict remains “correct only after a stated restriction.” Report SHA-256 is computed after saving and reported separately so that this file has an ordinary non-self-referential content hash.
