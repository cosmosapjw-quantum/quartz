# Origin102: paid information actions, calibrated utility and precision coupling

## Scope and source contract

This R02–R05 constructor extends Origin101 commit 2188cb28e1c8f15d422b67bcc34aeef3bbedbdb3. The computational object remains a separate metacontroller around the same fixed NN/MCTS evaluator. It chooses whether to purchase a finite observation action and which legal, proof-safe root move to recommend. These derivations give executable models; actual model fitting, forced-root integration, arena performance and independent R06 review are separate stages.

A game payoff is Y in {-1,0,1}. A continuation action a has utility U_a=Y_a-lambda C_future,a. For the NN lane lambda=.01 per physical evaluator call. Historical continuation labels start after action a is applied; current-root information costs are separate. The labels describe GEOM continuation against B32, not optimal game value or automatically the continuation of a repeatedly deployed new controller. All quantities are normalized algorithmic utilities; no thermodynamic energy or physical k_B T is silently substituted.

Verified historical data contain 4078 semantic contexts, 1141 (seed,history) roots, 192 roots with both a first backed return and a continuation label for at least two safe actions, 238 unordered pairs, and 115 canonical opening families. First-return and continuation-label conflicts are zero. DATA_AVAILABILITY102.json binds the source hashes and extraction. The extraction made zero evaluator calls and performed no fitting. Q02/Q03 and NN97/98 label provenance has been checked by the mapper: future costs exclude the information query at the present root.

neural100.py's auxiliary model predicts a first backed evaluator return. Its existing sigma^2 is coefficient-mean uncertainty, not full new-observation variance. The separate readout predicts terminal payoff/future-cost differences. Directly identifying these two targets would not define terminal value of computation. That defect is repaired below with a joint observation/utility model using real paired labels.

## R04 route portfolio

1. **First-backup Gaussian KG:** retain the old aux model and use its predicted observation contrast as a cheap acquisition proxy. This is executable but targets first-backed returns, so it cannot inherit a terminal-utility improvement theorem. Keep it as a clearly labelled alternate mutation, not the main selected claim.
2. **Joint terminal/observation Gaussian calibration:** fit first returns and continuation utilities jointly using raw initial features, then compute exact one-pair expected terminal decision gain within that declared working model. This is the main NN route.
3. **Bounded sequential pair completion:** on external engines, interleave b,r,b,r and stop after b,r when all possible second bounded returns yield the same final recommendation. This route depends on deterministic interval inclusion rather than Gaussian calibration. It is complementary and selected.
4. **Target information and Gaussian free energy:** derive precise information/precision observables from route2. They give a covariance-partition ablation and a cheap capacity bound; they are not an extra unconditional information bonus.

The inherited paid-prior, failed predictive-coding/joint genes and discount/readout components remain available. The new work changes a concrete missing operation: distinct root-edge observations can now be purchased, so predictive-error features have actual new evidence on which to act.

## Route 2: joint predictive model and the value of a pair

### Definitions

Fix a paid initial root context x and two distinct safe moves b,r selected using only information already available at that root. Let O_b,O_r be the first backed returns obtained by a declared forced sequence b,r, and U_b,U_r the historical target continuation utilities. Define

\[
Z=(O_b,U_b,O_r,U_r)^\top,\qquad
Z\mid x\sim {\cal N}(\mu(x),\Sigma(x)).
\]

This is an across-context predictive working model. It does not assert that successive adaptive MCTS visits are IID draws from a fixed arm distribution. In particular, the present production design purchases at most one first return per arm; a second return needs a new observation model.

Let

\[
\ell=(0,-1,0,1)^\top,\quad
H=\begin{pmatrix}1&0&0&0\\0&0&1&0\end{pmatrix},
\quad \Delta=\ell^\top Z=U_r-U_b,\quad O=HZ.
\]

Write

\[
m=\ell^\top\mu,\quad m_O=H\mu,\quad
v=\ell^\top\Sigma\ell,\quad
V=H\Sigma H^\top,\quad c=H\Sigma\ell.
\]

Assume V is positive definite and the joint covariance is positive semidefinite. Strictly positive regularization makes the nondegenerate case straightforward; zero-variance limits are stated below.

### Proposition 1: the observable improvement is a Schur projection

After observing o, Gaussian conditioning gives

\[
m^+(o)=E[\Delta\mid O=o,x]
=m+c^\top V^{-1}(o-m_O),
\]
\[
v^+=\operatorname{Var}(\Delta\mid O,x)
=v-c^\top V^{-1}c.
\]

Before the observation, the random posterior mean satisfies

\[
m^+(O)\mid x\sim{\cal N}(m,s^2),\qquad
s^2=c^\top V^{-1}c=v-v^+\ge0.
\]

Proof: express the centered difference as
\[
\Delta-m=c^\top V^{-1}(O-m_O)+\eta.
\]
The residual has covariance zero with O and variance v-c^T V^{-1}c. Joint normality makes it independent of O. The covariance of the first term is c^T V^{-1} V V^{-1}c. The Schur complement is nonnegative because the joint covariance is PSD.

The posterior-mean shift is the part of uncertainty that this computation can resolve. It is not v itself, and it is not the variance of arbitrary rollout returns. If c=0, the observations may be highly variable or informative about other quantities, yet this computation has zero information about the terminal difference under the model.

### Proposition 2: exact two-action expected value of sample information

The no-purchase model-optimal decision selects r if m>0 and otherwise b. After purchase it selects r if m^+(o)>0 and otherwise b. Tie metadata must preserve the designated incumbent.

For s>0, put d=|m| and
\[
g(d,s)=s\phi(d/s)-d\Phi(-d/s),
\]
where phi and Phi are the standard normal PDF/CDF. Then

\[
G=E[\max(0,m^+(O))]-\max(0,m)=g(|m|,s).
\]

For s=0, G=0 by continuity.

Proof: subtract U_b from both decisions. Its conditional mean changes after observation, but its change has expectation zero by the tower property. Only the positive part of the difference remains. If X=m+sZ, Z~N(0,1),
\[
E[X_+]=\int_{-m/s}^{\infty}(m+sz)\phi(z)\,dz
=m\Phi(m/s)+s\phi(m/s).
\]
Subtracting max(0,m) yields the stated symmetric expression.

For Bayesian simple regret
\[
{\cal R}(x)=E[\max(0,\Delta)\mid x]-\max(0,m),
\]
the expected reduction after this pair is exactly G. The first term remains constant in expectation under conditioning; the second increases by G. This result concerns this fixed two-action, fixed-continuation model. It does not establish global MCTS optimality, global policy noninferiority or optimal sequential stopping.

An acquisition gate using G must compare against the calibrated prior decision. If the no-query branch always returns some older b even when m>0, the baseline value is different and G is not its exact gain. Therefore CAL_PRIOR is a required no-query ablation alongside the inherited PAID_PRIOR.

### Proposition 3: a conservative physical-call price

Let K_now be the additional physical evaluator calls of the forced pair, distinct from visits and from already-paid root work. If the implementation verifies 0<=K_now<=2, then for lambda=.01 a conservative purchase charge is kappa=.02.

Under the declared joint model and target continuation, purchasing only when
\[
G>\kappa
\]
gives expected net gain
\[
G-\lambda E[K_{\rm now}\mid x]\ge G-\kappa>0
\]
relative to the calibrated no-purchase pair decision.

This is a model-level conditional guarantee with a verified call cap. CPU overhead is a separate measured cost and is not covered by a call-only price. Cache hits or terminal shortcuts can lower actual calls; they do not justify dropping their accounting. A lower expected-cost model is a future option, not silently substituted into this conservative gate.

Finite examples: with s=.2, g(0,s)=.0797884560803, g(.1,s)=.0395593114803, g(.3,s)=.00586135875252. At charge .02, the first two buy and the last stops. These are constructed Gaussian examples, not game measurements.

## Calibration with usable historical targets

The raw initial feature map already exists as aux_features(initial,seed,[a]) and has dimension24. It uses the initial paid prior, proof bounds, geometry, move count and declared checkpoint indicator, without a learned terminal-label predictor. A concrete calibration design uses concatenated raw features of b,r and target (O_b,U_b,O_r,U_r).

A family-balanced weighted ridge fit can use
\[
P=(\alpha I+X^\top W X)^{-1},\qquad M=P X^\top W Z,
\]
with frozen positive alpha, and a regularized positive definite residual output covariance S. The predictive working model is
\[
\mu(x)=x^\top M,\qquad \Sigma(x)=(1+x^\top P x)S.
\]

The leading 1 is essential: it includes new-context residual uncertainty. x^T P x alone is only coefficient-mean uncertainty. Estimating S and then using this Gaussian model is empirical-Bayes/working calibration; a fully marginalized unknown-covariance Bayesian predictive distribution would generally be Student-t. The exact Gaussian KG statement is conditional on the adopted Gaussian working model.

Count family weights once. If all unordered pairs of a family are used, distribute a total weight1 across those pairs and split each pair's weight equally across its two swapped representations. Cross-validation must split canonical opening families, keeping seeds, roles, shared roots and swapped examples together. Cross-fitting raw features avoids leaking the already-trained terminal heads into the validation target. Coefficient fitting and covariance regularization are frozen before prospective games.

Historical pairs were observed under older adaptive allocation policies. The new forced-pair collection can shift that support. Record first-return prediction residuals, interval coverage and fresh outcomes; a fitted covariance is not automatically calibrated because it is PSD.

### Swap equivariance

Let J swap the two raw feature blocks, and T swap the two output pairs. Dataset augmentation maps (x,z) to (Jx,Tz). With equal augmented weights, isotropic ridge and a swap-invariant output prior, the normal equations imply JM=MT, hence mu(Jx)=T mu(x), and the leverage x^T P x is invariant. The output covariance obeys TST^T=S. Let Q swap the two observation coordinates. Under algebraic relabelling, m changes sign, V transforms to Q V Q^T and c transforms to -Q c; s^2 and G are invariant, and posterior m^+ changes sign when observations are relabelled. This is relabelling of the recorded random variables, not a claim that reversing the physical query order of a stateful search yields the same stream.

This is an exact arithmetic statement. Production verifies finite residuals and uses a declared physical-action/incumbent tie rule. Swapping the training representation does not authorize changing the semantic incumbent on a tie.

## Precision-weighted prediction error and a PSD-preserving integration ablation

### Proposition 4: Gaussian free-energy minimization equals the conditional update

For v>0 define A=c/v and R=V-cc^T/v. If R is positive definite, the equivalent generative model is
\[
O=m_O+A(\Delta-m)+\epsilon,\qquad \epsilon\sim N(0,R).
\]

At fixed observed e=o-m_O, the negative log posterior, up to constants, is
\[
F(\Delta)=\frac{(\Delta-m)^2}{2v}
+\frac12[e-A(\Delta-m)]^\top R^{-1}[e-A(\Delta-m)].
\]

Its unique minimizer and curvature are
\[
\hat\Delta=m+\tau^2 A^\top R^{-1}e,\qquad
\tau^{-2}=v^{-1}+A^\top R^{-1}A.
\]
The Woodbury identity gives
\[
\tau^2=v-c^\top V^{-1}c,\qquad
\tau^2A^\top R^{-1}=c^\top V^{-1}.
\]
Thus Gaussian precision-weighted prediction-error minimization reproduces the exact conditional mean in Proposition1.

For a Gaussian variational q, the usual identity F[q]=KL(q||p(Delta|o))-log p(o) gives the same optimum when q can represent this Gaussian posterior. This is a concrete mathematical use of a predictive-coding/FEP motif. It is not evidence for a biological mechanism or a general active-inference theory of game mastery.

### Partition versus full integration

Partition S into the two arms (O_b,U_b) and (O_r,U_r). Define
\[
S_{\rm ADD}=\operatorname{diag}(S_{bb},S_{rr}),
\qquad S_{\rm FULL}=S.
\]
Both are PSD because principal covariance blocks are PSD. Keep means, features and observed pair fixed. Apply the same H,ell transformation and Gaussian update separately to these two models.

This removes cross-arm covariance while preserving within-arm observation/utility coupling. It avoids an invalid shortcut: zeroing only offdiagonal observation covariance while retaining arbitrary target-observation cross terms can violate the Schur condition. No such selective incompatible edit is permitted.

FIXED_ADD versus FIXED_FULL isolates this covariance integration effect at identical purchased observations. KG_ADD versus KG_FULL combines that posterior difference with acquisition differences, and must be interpreted accordingly. Neither construction is IIT Phi; the partition is a declared predictive-model ablation without a causal intervention or IIT axiom set.

A fully specified finite example is
\[
\mu=(.2,.2,.1,.1)^\top,\quad
S=\begin{pmatrix}
.5&.3&.25&.25\\
.3&.3&.25&.25\\
.25&.25&.5&.3\\
.25&.25&.3&.3
\end{pmatrix}.
\]
Here m=-.1. FULL has v=.1, s^2=.02; ADD has v=.6, s^2=.36. The shared uncertainty in the two utilities mostly cancels in their difference under FULL. Numerical values and an observed-error example are in THEORY_CHECKS102.json. This example shows how covariance integration can alter both a purchase and a recommendation; it does not prove that FULL will fit actual games better.

## Information theory gives a useful bound, not a replacement objective

### Proposition 5: target information determines resolvable variance at fixed prior variance

For v>0 and v^+>0,
\[
I(\Delta;O\mid x)=\frac12\log\frac{v}{v^+},
\qquad
s^2=v(1-e^{-2I}).
\]

Proof: subtract conditional differential entropy .5log(2 pi e v^+) from prior differential entropy .5log(2 pi e v). Substitute v^+=v-s^2. Information is measured in nats.

For d>=0,s>0,
\[
\partial_s g=\phi(d/s)>0,\qquad
\partial_d g=-\Phi(-d/s)\le0,\qquad
0\le g(d,s)\le s/\sqrt{2\pi}.
\]
Consequently at fixed v and d, greater target information means greater one-pair decision value. Across roots with different gaps and target scales, the same information gain need not have the same decision value.

A cheap capacity screen is
\[
s/\sqrt{2\pi}\le\kappa\ \Longrightarrow\ G\le\kappa.
\]
More tightly, g<=s phi(d/s). Such bounds can skip an expensive CDF evaluation when they are implemented with suitable floating arithmetic. They do not replace the actual calibrated gain near the threshold.

If c=0, I(Delta;O)=G=0 even when O contains a high-entropy nuisance variable. This gives a direct code-level remedy for undirected information bonuses: measure information about the terminal utility difference, then convert it to decision value with its gap and scale.

### Sequential Schur decomposition, retained for later acquisition work

For V positive definite,
\[
s^2=\frac{c_b^2}{V_{bb}}
+\frac{(c_r-V_{rb}c_b/V_{bb})^2}
 {V_{rr}-V_{rb}^2/V_{bb}}.
\]
The second nonnegative term is the incremental predictive contribution of the rival observation after the incumbent observation. This follows by completing the square in c^T V^{-1}c. It makes redundancy and complementary information explicit, without replacing the current two-observation production contract with an untested sequential purchase policy.

## Route 3: exact bounded completion of an external-engine pair

The full control must use interleaved order b,r,b,r. Comparing to the old blocked b,b,r,r order would change tree/cache/RNG evolution and invalidate a same-stream argument.

After one new bounded return x_i per arm, a full two-return retained score is
\[
q_i=\operatorname{clamp}_i\left[
 \frac{\delta w_i+x_i+y_i}{\delta n_i+2}
\right],\quad -1\le y_i\le1.
\]
The possible full-score interval is
\[
L_i=\operatorname{clamp}_i\left[
 \frac{\delta w_i+x_i-1}{\delta n_i+2}
\right],\quad
U_i=\operatorname{clamp}_i\left[
 \frac{\delta w_i+x_i+1}{\delta n_i+2}
\right].
\]
For ties assigned to b, L_b>=U_r certifies b; L_r>U_b certifies r. Otherwise compute the remaining b,r returns. Monotonicity of the clamps and denominator positivity prove the certificate for arbitrary bounded second returns; no IID or normality assumption is used.

For n_b=n_r=4, w_b=1,w_r=0,delta=1, initial two-return bounds overlap. After x_b=1,x_r=-1, L_b=1/6 and U_r=0, so the remaining two simulations can be omitted with the same full-control recommendation.

The multi worker's SEQUENTIAL_PAIR102.md specifies actual IEEE stored-sum bounds and ordering, and SEQUENTIAL_CHECK102.json supplies exact and floating finite checks. A game-wide equivalence claim additionally requires evaluator reset/purity or matched persistent state; local recommendation identity alone does not certify later cache costs. CPU and physical-call savings remain actual C-stage measurements.

## Computational handoff for this bounded cycle

NN production arms: PAID_PRIOR, CAL_PRIOR, FIXED_ADD, FIXED_FULL, KG_ADD, KG_FULL. The pair selector and admissibility rule are frozen before fresh outcomes. CAL_PRIOR chooses using m, fixed arms always acquire the declared admissible pair, and KG arms acquire only when their own model gain exceeds the same .02 conservative price. Both fixed arms receive exactly the same two first-return observations on a matched root. All return the same declared incumbent on m=0 ties.

At most2 new forced visits are purchased by this NN policy. Each must target a distinct safe root edge, expose its backed return and physical calls, and preserve legal/proof masks. The production pair begins at k=0 with zero-visit root edges; record the actual root-backed return directly (or the first n=1 stored sum). For diagnostic revisits, record the returned backup at the update rather than inferring it from a difference of rounded cumulative sums; that difference can slightly exceed [-1,1] even when the added return is bounded. Actual k4 diagnostic coverage may use two rounds, but the first-return Gaussian theorem is not silently applied to second returns.

Use a stable 2x2 solve or Cholesky factorization for V; avoid unnecessary explicit inversion. Preserve covariance PSD by construction and reject materially invalid covariance. Treat s=0 by its analytic limit. Tail cancellation in g requires stable erfc evaluation or a certified upper-bound skip; near-threshold arithmetic must be tested with the same runtime implementation. Mean projection, target ordering and future-cost units are locked by the calibration artifact.

Match each Quartz arm against the same NN/evaluator baseline. Prospective families, model coefficients, source/binary identity and analysis are frozen before games. Primary efficacy compares fresh family utilities and actual calls, with censored outcomes bounded. Correlated ablations may guide separate exploration weights, but overlapping contrasts are not independent Bayesian observations.

## Evidence status

The propositions are directly derived under the stated assumptions. LITERATURE102.json maps the primary sources to the reused concepts. Wolfram independently returned zero for the two KG derivative residuals and its Gaussian positive-part integral residual. Author finite checks cover Gaussian Schur/precision/swap identities and numerical quadrature; they are not independent R06 review. Historical availability is a data-reuse result, not evidence that the new policy improves game performance.

No strong no-go is proposed. The selected routes remove concrete implementation obstacles: distinct paid observations, terminal-target calibration, covariance-safe integration, and certified external pair completion. Remaining obligations are independent proof review, actual C-stage implementation, family-held-out calibration diagnostics, frozen prospective games and measured total cost.
