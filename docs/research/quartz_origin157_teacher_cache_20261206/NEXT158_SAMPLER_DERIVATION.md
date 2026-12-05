# Next158 sampler design: charge scoring, then bound stale proposals

Date: 2026-12-06, Asia/Seoul. Status: **derived research design; not implemented or experimentally evaluated**. These propositions are not added retrospectively to Origin157 R01–R10 and receive no empirical credit. Origin157's allocation, shadow, stream results and registered hypotheses remain unchanged.

The concrete motivation is the measured residual cost after persistent transport: the stream reproduces all 1,104 recorded requests/responses and all 23 head trajectories exactly, while its sampled phases still cost 1.8618–4.2619 times their historical uniform counterparts. This comparison is descriptive and uses the source-bound reports under `RUN/stream157` and `RUN/shadow157`; it is not a future performance guarantee. A useful next change must reduce full-population scoring work, not merely cache its output while still computing every current gradient.

## Definitions and conventions

For a fixed finite training population, let `w_i=1/n`, `g_i(theta)=grad ell_i(theta)` and `mu(theta)=sum_i w_i g_i(theta)`. Norms are Euclidean for vector parameters and Frobenius for a policy-head matrix. Sampling probabilities `q_i>0` are fixed before each minibatch. Draw `m` indices independently with replacement and use

\[
\widehat g_t=\frac1m\sum_{b=1}^{m}\frac{w_{I_b}}{q_{I_b}}g_{I_b}(\theta_t).
\]

Conditioned on the pre-minibatch history, including `theta_t` and the actual proposal `q`, the fresh draws satisfy

\[
\mathbb E[\widehat g_t]=\mu_t,\qquad
\mathbb E\|\widehat g_t-\mu_t\|^2=\frac{V_t(q)}m,
\quad V_t(q)=\sum_i\frac{w_i^2\|g_i(\theta_t)\|^2}{q_i}-\|\mu_t\|^2.
\]

A stale proposal changes variance, but does not bias this estimator if it has full support and the denominator is the **actual sampling probability**. The gradient itself must be evaluated at the current parameters. Replaying an old gradient would be a different, generally biased algorithm.

## 1. Incorporating the fixed scoring cost

Let `K>=0` be proposal construction/scoring overhead for an update, and `c_i>0` the actual marginal cost of evaluating the selected current example gradient. Assume these costs are conditional expected costs, additive over the minibatch, and `K` is independent of the subsequently selected indices. Then

\[
\mathbb E[C]=K+m\sum_iq_ic_i,
\qquad
\mathbb E[C]\;\operatorname{tr}\operatorname{Cov}(\widehat g_t)
=\left(\frac Km+\sum_iq_ic_i\right)V_t(q)
=\left(\sum_iq_i\widetilde c_i\right)V_t(q),
\quad \widetilde c_i=c_i+\frac Km.
\]

Thus the existing exact mean-subtracted cost–variance problem applies to the effective costs `c_i+K/m`. For fixed current gradients, `a_i=w_i^2||g_i||^2` and `B=||mu||^2`, its unconstrained solution has

\[
q_i^*=\sqrt{\frac{a_i}{\kappa\widetilde c_i+B}},\qquad \sum_iq_i^*=1,
\]

with the previously stated zero-gradient/zero-mean degeneracies. Adding an exploration mixture preserves unbiasedness but is not labelled the exact optimum. `K/m` has time units, as do `c_i`; the objective has time times squared-gradient units. This is a product of expected cost and variance, not an expectation of a possibly correlated product, a fixed-wall-budget stopping theorem, or a proof of faster optimization.

For a proposal reused for a predetermined `tau` updates, the accounting allocation `K/tau` gives an average fixed overhead, hence an effective term `K/(m*tau)`. It does **not** make the changing-gradient block objective identical to the refresh-time objective. Adaptive stopping also requires charging the realized block length. The prospective experiment must measure current gradient/replay costs; Origin157's already-paid teacher-acquisition proxy is not a substitute.

## 2. A variance envelope for a stale proposal

Fix `0 < epsilon <= 1`. Refresh at step `s`, keep `q_i>=epsilon/n`, and suppose

\[
\|g_i(\theta_t)-g_i(\theta_s)\|\le L_i D_{s,t},
\qquad D_{s,t}\ge\|\theta_t-\theta_s\|.
\]

For a hypothetical common draw `I~q`, define `Z_t=w_I g_I(theta_t)/q_I`. Apply the triangle inequality in the Hilbert space of centered square-integrable random vectors:

\[
\sqrt{V_t(q)}
\le\sqrt{V_s(q)}+
\sqrt{\operatorname{Var}(Z_t-Z_s)}
\le\sqrt{V_s(q)}+
\sqrt{\sum_i\frac{w_i^2\|g_i(\theta_t)-g_i(\theta_s)\|^2}{q_i}}.
\]

Centering can only reduce the second moment. Substituting the Lipschitz bound and the support floor yields

\[
\boxed{\sqrt{V_t(q)}\le\sqrt{V_s(q)}+
\frac{D_{s,t}}{\sqrt{\epsilon}}\sqrt{\frac1n\sum_iL_i^2}.}
\]

For a fixed-feature legal-softmax head with augmented hidden/bias vector `h_i` and fixed nonnegative target mass `nu_i=sum_a target_ia`, a valid implementation **sets `L_i := nu_i||h_i||^2/2`**, an upper bound on the actual per-example gradient Lipschitz constant. Do not substitute a smaller observed curvature estimate without a separate upper-bound argument. This bound uses the full augmented vector, the legal support and the actual target mass. It follows from the categorical covariance operator norm bound `1/2`; it does not require equal action counts across roots.

The limiting cases are consistent: zero parameter displacement gives the refresh-time variance; `epsilon` approaching zero removes the uniform support protection and can make the bound unusable. No independence of `theta_t` from the past is required—only fresh sampling conditional on the pre-update history.

## Executable refresh contract

At a refresh, compute and pay for the full scoring information once, save the actual mixed `q`, `sqrt(V_s(q))`, the Lipschitz aggregate computed using `L_i := nu_i||h_i||^2/2`, the refresh head identity and the data/mask/target identities. Validate `0 < epsilon <= 1`. Predeclare a variance tolerance `V_limit` using training-side quantities, a maximum proposal age, and a conservative numerical allowance. Before each later update, reuse `q` only if

`sqrt(V_s(q)) + D_upper*L_rms/sqrt(epsilon) + allowance <= sqrt(V_limit)`.

Otherwise refresh before drawing the next minibatch. An inexpensive valid displacement bound is the accumulated update length, `D_upper=sum_{k=s}^{t-1} eta_k||g_hat_k||`, plus applicable rounding allowances; these update norms are already available from the SGD trace. The bound must also account for any additional parameter modification, or invalidate the cache. A fixed maximum age handles an envelope that is too permissive for the intended comparison.

On reuse steps, calculate **only the selected current gradients** and correct with the stored actual `q_i`. Calling the present full-population residual/Gram scorer first and merely suppressing the native call does not implement the proposed saving. Record refresh causes, realized ages, scoring CPU, selected-gradient CPU, transport/setup CPU, actual probabilities, every update and the final model. A fresh-score baseline, uniform baseline and stale-score candidate must share their predeclared initialization, example population, step count and random variates. Final heldout evaluation must not choose the refresh tolerance or checkpoint.

## Numerical limits and stop gates

The derivation is exact-arithmetic mathematics. A float64 envelope with a tolerance is a numerical check unless outward error bounds are supplied. Compute centered variance or a stable equivalent, retain its scale, and distinguish underflow/overflow from a valid zero. Use finite positive probabilities and verify normalization. Floating normalization of the target need not give mass exactly one; keep the actual `nu_i`. Fixed hidden features are essential to the stated `L_i`: a full-network base step, changed legal support, target update, model reload or stochastic hidden layer must invalidate this certificate. A separate full-network bound or explicitly heuristic proxy study would be required for that setting.

Stop or classify the candidate as unsuccessful if current-gradient importance correction is wrong, cache identity fails, a finite replay exceeds the declared envelope beyond its numerical allowance, or complete measured cost fails the predeclared gain criterion at the chosen learning constraint. Exact-update unbiasedness alone is insufficient for promotion. Report every game's family outcome and distinguish scoring amortization from teacher-generation cost. Any reduction in training time still requires an independently matched deployment/strength study before a root-decision claim.
