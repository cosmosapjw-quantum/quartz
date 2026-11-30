# Origin100 independent R6 proof audit

## Normalized target and primary verdict

**Primary verdict: correct only after a stated restriction.** The discounted readout certificate, correlated/biased retention optimum, Gibbs identity and robustness bound, coherent VOI bound, Gaussian identity, and predictive log-score decomposition are mathematically correct under their declared conditions. The interpretation of the last comparison must be restricted to **additional predictive value from Z plus differences in model approximation**. A comparison of `q_f(Y|X,Z)` with `q_b(Y|X)` does not identify interactions; it is not a joint-versus-additive comparison. A strictly positive, correctly specified counterexample below establishes that point.

This is one bounded, independent R6 pass. It contains a fresh derivation and targeted computation, with no recursive delegation. No claim about novelty, game strength, prospective payoff improvement, or historical MQFT theorem validity is made. No source or production code was changed. The author's `THEORY_CHECKS100.json` and verdict were not read or used.

### Revision and authority

- Source: `/workspace/scratch/1af264d9e784/work100/theory_agent/THEORY100.md`.
- Source SHA-256: `646c077375f15d04a1e20ec1444b6bdf2ae22b69beb553f02ec0e16255a7337d`.
- Inspected author checker: `/workspace/scratch/1af264d9e784/work100/theory_agent/verify_theory100.py`.
- Checker SHA-256: `7ad63fa4d72099e39c66d4873f7712c726f3a86ff44463f69a038c9f4b3a9533`.
- Instructions read through the skills API: mathbox proof-audit and its relevant general/computational checklists; PhysMath Research Loop 1.3.0, `references/THEORY_LOOP.md` (R6), and `references/POLICY_INTEGRATION.md`.
- Independence: isolated delegated agent, supplied raw source and checker; no author result file or suspected finding supplied. The reviewer independently implemented selected boundary checks and the counterexample. This does not imply independence of underlying model training or replace proof.

## Claim cards and obligation matrix

| Claim | Quantified domain and conclusion | Result |
|---|---|---|
| Discounted readout | For `n_a>=0`, `abs(w_a)<=n_a`, `k>0`, fixed `delta>=0`, all `s_a in [-k,k]`, fixed action-specific monotone clamps and incumbent-preserving ties: `c_b(L_b)>=c_r(U_r)` implies challenger cannot win strict readout. | **passed** |
| Uniform-discount polynomial | On a compact discount interval in `[0,infinity)`, nonnegative minimum of the given polynomial certifies the unclamped comparison for every discount. | **passed** |
| Correlated retention | Square-integrable errors against the same target, finite nonempty interval `[0,alpha_max]`: projection of `(B-C)/D` minimizes risk for `D>0`; all coefficients minimize it for `D=0`. | **passed** |
| Discount conversion | For `n,k>0` and `alpha_max=n/(n+k)`, the stated inverse maps the optimal coefficient to `[0,1]`. | **passed** |
| Gibbs | Finite option set, real utilities, `tau>0`, strictly positive normalized prior, and a uniform error bound: identity, unique maximizer, and stated expected regret bound. | **passed** |
| Coherent VOI | At a fixed paid record, integrable action utilities and attained maxima, coherent preposterior law: nonnegative VOI; per-action oscillation at most `L` implies the stated TV and information upper bounds. | **passed** |
| Two-action/Gaussian identity | Integrable coherent posterior means; Gaussian preposterior gap only where explicitly assumed; degenerate `s=0` by continuity. | **passed** |
| Predictive decomposition | True and fitted conditional laws with appropriate common supports and finite expected logs/KLs: displayed decomposition. | **passed** |
| Interpretation as an interaction test | Positive full-versus-baseline score gain identifies additional predictive interactions or constitutes a joint-versus-additive comparison. | **failed**, explicit counterexample |
| Path preservation, empirical generalization, production numerical behavior | Requires the separately stated operational constraints, family-separated evaluation, and production arithmetic checks. | **conditional**, not inferred from these identities |
| Novelty, native-PUCT universality, game strength | Not claims proved by these calculations. | **out of scope** |

The finite-action game context supplies attained maxima. For a generalized infinite action space, replace `max` by a measurable supremum and state the corresponding integrability/selection conditions; no such extension was audited. Throughout the VOI calculation the paid record is held fixed. If F itself is random, the pointwise information is the KL expectation under the conditional law at the realized record; ordinary scalar conditional mutual information averages over F.

## Dependency graph

1. Bounded new sums and positive denominators -> endpoint enclosure -> monotone action-specific clamps -> strict readout certificate. Positive cross multiplication -> polynomial criterion -> elementary compact-interval quadratic minimization. All leaves are definitions, inequalities, and tie convention.
2. Same-target errors and finite second moments -> expansion of squared loss -> nonnegative `D` -> convex quadratic minimization/projection -> monotone rational conversion between alpha and delta. All leaves are internal algebra and almost-sure equality of a nonnegative integrable variable with zero expectation.
3. Finite normalized positive prior and positive temperature -> Gibbs normalization -> direct KL identity -> comparison with a true-optimal point mass -> uniform-error replacement. All leaves are internal finite sums and KL nonnegativity.
4. Coherent conditional law -> tower property/convexity -> VOI and two-action gap identities. Bounded utility oscillation -> TV dual bound -> Pinsker and Jensen -> information bound. The Pinsker step is reconstructed below, so no unchecked literature leaf is needed.
5. Common conditional laws and finite expected logarithms -> insertion/subtraction of true log densities -> predictive decomposition. The extra interaction interpretation does **not** follow from this graph.

The contextual literature citations and MQFT historical correspondence are not necessary leaves for these algebraic claims. They were not re-audited in this bounded pass.

## Independent derivations and boundary checks

### 1. Discounted readout and clamps

For each action, `delta*n+k>0`, so

\[
q_a-L_a=\frac{s_a+k}{\delta n_a+k}\ge0,
\qquad U_a-q_a=\frac{k-s_a}{\delta n_a+k}\ge0.
\]

Applying the action's own monotone map gives

\[
c_b(q_b)\ge c_b(L_b)\ge c_r(U_r)\ge c_r(q_r).
\]

This proves precisely the declared strict, incumbent-preserving decision statement. It does not require the fresh sums to be independent or identically distributed. It remains valid at `n_a=0` because boundedness then forces `w_a=0`, and at `delta=0` because denominators remain `k>0`.

Direct multiplication yields

\[
(\delta w_b-k)(\delta n_r+k)
-(\delta w_r+k)(\delta n_b+k)
=\delta^2(w_bn_r-w_rn_b)
+\delta k(w_b-w_r-n_b-n_r)-2k^2.
\]

There is no sign reversal. A quadratic's minimum on a compact interval occurs at an endpoint or an interior vertex with positive quadratic coefficient. The value at zero is strictly negative for `k>0`, exactly as stated. A singleton proof clamp can nevertheless certify at zero. Between clamp breakpoints each bound is constant or its original rational function; positive-denominator multiplication gives degree at most two. Identically satisfied breakpoint equations need no split, and empty/out-of-domain roots are discarded.

The independent finite check covered 10,368 exact rational snapshots with `n_b,n_r` from 0 to 2, `k` in `{1,2}`, discounts `{0,1/4,1,3}`, four proof intervals per action, and endpoint/midpoint fresh sums. All 2,949 certified snapshots passed. The analytic enclosure, not enumeration, covers all real fresh sums and all allowed counts.

### 2. Biased and correlated retention

The mixed error equals `e_f+alpha*(e_o-e_f)`. Therefore

\[
R(\alpha)=B+2\alpha(C-B)+\alpha^2D,
\qquad D=\mathbb E(e_o-e_f)^2\ge0.
\]

For `D>0`, completing the square gives

\[
R(\alpha)=D\left(\alpha-\frac{B-C}{D}\right)^2
+B-\frac{(B-C)^2}{D}.
\]

Projection onto the allowed interval follows directly. If `D=0`, the square difference vanishes almost surely, so `e_o=e_f`, `A=B=C`, and risk is constant. Both nonzero bias and cross correlation are allowed. Weighted empirical versions are the same finite sum under nonnegative normalized weights; row independence is not needed for minimization, but is not created by this calculation.

On `[0,n/(n+k)]`, alpha is strictly below one, and

\[
\delta=\frac{k\alpha}{n(1-\alpha)},\qquad
\frac{d\delta}{d\alpha}=\frac{k}{n(1-\alpha)^2}>0.
\]

The two endpoints map to 0 and 1. The inverse does not apply to `n=0`; the source correctly imposes `n>0` here. Five exact targeted panels exercised equal errors, opposite biased errors, perfect old prediction, perfect fresh prediction, and a correlated endpoint-limited case; 505 direct-loss comparisons passed.

### 3. Gibbs identity and robustness

From `log p*_c=log pi_c+Uhat_c/tau-log Z`, direct summation yields the stated identity, including simplex boundary points with `0 log 0=0`. KL nonnegativity and equality only at identical laws establish uniqueness.

For the true-best option j, optimality against its point mass gives

\[
\mathbb E_{p_*}\widehat U-\tau D_{KL}(p_*\Vert\pi)
\ge \widehat U_j-\tau\log(1/\pi_j).
\]

Consequently

\[
U_j-\mathbb E_{p_*}U
\le 2\epsilon+\tau\log(1/\pi_j)
-\tau D_{KL}(p_*\Vert\pi)
\le 2\epsilon+\tau\log(1/\pi_j).
\]

The source's bound is thus conservative and correct. All terms have utility units; logarithms and KL are dimensionless. The positive-prior assumption is essential for comparison with j. Eighteen deterministic panels covered a singleton simplex, a rare optimal option, low temperature, and nonzero bounded errors. Vertex identity residual was at most `8.89e-16`.

### 4. Coherent VOI and two-action formula

Hold the paid record fixed and write `mu_a(z)=E[u_a|z]`, `mu_a=E_Z mu_a(Z)`. Convexity of the maximum implies nonnegative VOI. For each observation,

\[
\max_a\mu_a(z)-\max_a\mu_a
\le\max_a\{\mu_a(z)-\mu_a\}
\le L\,TV(p_z,p).
\]

The last step follows by subtracting each utility's lower bound and applying the TV dual bound for functions in `[0,L]`. KL contracts under partition into an event and its complement by the log-sum inequality. For binary relative entropy `d(r||s)`, `d(s||s)=0`, its first derivative at r=s vanishes, and its second derivative in r is `1/[r(1-r)]>=4`. Hence `d(r||s)>=2(r-s)^2`. Taking events approximating the TV supremum proves `TV^2<=KL/2`; infinite KL is trivial. Jensen then gives

\[
\mathbb E_Z TV(p_Z,p)
\le\sqrt{\mathbb E_Z D_{KL}(p_Z\Vert p)/2}
=\sqrt{I(\Theta;Z)/2}
\]

under the conditional law at this fixed record. Twenty-seven independent finite panels included noiseless observations, no information, asymmetric priors, identical action utilities, and zero utilities; all direct VOI, TV and information bounds passed.

For two actions the sum of posterior means cancels by the tower property, leaving half the increase in the absolute mean gap. When `m>=0`, this is `E[(-M_Z)_+]`; integrating the negative tail of `N(m,s^2)` gives `s*phi(m/s)-m*Phi(-m/s)`. Symmetry replaces m by its absolute value. At `s=0` it is zero, and at `m=0` it is `s/sqrt(2*pi)`.

A usage constraint remains: when the modeled action utilities are bounded, their posterior mean gap is bounded, so a nondegenerate exact Gaussian gap is impossible. The displayed Gaussian identity is correct as a separate hypothesis/model; applying it to bounded game payoffs requires labeling it an approximation. This is not a refutation of the conditional identity, and no calibrated Gaussian applicability was established here.

### 5. Predictive decomposition

Insert the true densities pointwise:

\[
\log\frac{q_f}{q_b}
=\log\frac{p_f}{p_b}
-\log\frac{p_f}{q_f}
+\log\frac{p_b}{q_b}.
\]

Joint expectation gives conditional mutual information in the first term, the full-model conditional KL in the second, and baseline conditional KL after marginalizing Z in the third. The signs in the source are correct. Finite expected terms and support assumptions are sufficient.

## Concrete finding F1: additional covariates do not identify interactions

**Classification: FIX_SOON, representation/interpretation defect.** It blocks an interaction-specific claim, not use of the predictive decomposition or construction of the controller.

The source states that its comparison is a “joint-versus-additive log-score gain” testing “additional predictive interactions.” The specified baseline omits Z altogether, so this implication fails even for oracle predictions.

Let X and Z be independent fair bits and let

\[
P(Y=Z\mid X,Z)=3/4,
\qquad P(Y\ne Z\mid X,Z)=1/4.
\]

All conditional outcome probabilities are strictly positive. The baseline oracle is `p_b(Y|X)=1/2`. The full oracle has the additive logistic representation

\[
\operatorname{logit}P(Y=1\mid X,Z)
=-\log3+2(\log3)Z.
\]

There is no X effect and no XZ interaction. Yet setting both fitted models equal to their corresponding oracles yields

\[
\mathbb E\log\frac{q_f}{q_b}
=I(Y;Z\mid X)
=\tfrac34\log(3/2)+\tfrac14\log(1/2)
=0.13081203594113697>0.
\]

The independent calculation recovered this value, with zero additive-logit residual. Thus even perfect calibration does not rescue the interaction interpretation.

**Minimal repair:** call the existing statistic a “full-versus-baseline held-out predictive log-score gain” and say it tests the additional predictive value of the specified features, with the already declared calibration caveat. If an interaction-specific comparison is intended, give both models the same X and Z variables and explicitly restrict one to an additive family. The corresponding exact identity is then the difference of approximation KLs under the same true `p(Y|X,Z)`; the conditional-MI interpretation from omitting Z is no longer the appropriate label. No extra audit cycle is needed to apply this wording restriction.

## Computation/source checks and remaining obligations

Independent execution:

```text
python /workspace/scratch/1af264d9e784/work100/review_theory100/independent_checks.py
```

Observed exit status: 0. Outputs: `INDEPENDENT_CHECKS.json` and the console record. The checker does not load or execute the author's result file or overwrite any theory-agent artifacts.

The author checker was inspected for its assertion domains: bounded rational discount tests, sampled action-specific clamp intervals, empirical risk comparisons, finite Gibbs panels, Gaussian quadrature, finite coherent VOI models, and predictive decomposition panels. These are sanity checks of the stated finite ranges, not exhaustive proofs. Its ordinary-exponential partition reconstruction is safe only within its small tested range; the proposed production log-sum-exp requirement remains separate. The independent Gibbs checks use log-normalization and include a smaller temperature and singleton case.

**Strongest safe result:** the mathematical formulas establish the specified bounded readout safety, quadratic-family retention optimum, finite Gibbs robustness, and coherent information-value/decomposition relations. The full-versus-baseline predictor comparison can assess added predictive value but does not isolate statistical interactions. No material algebraic defect was found in the requested core identities.

**Cheapest next action:** apply the F1 terminology/scope restriction. Production cost accounting, floating-point skip conservatism, model calibration, and held-out gameplay remain their already declared separate tasks; this audit creates no new gate for executing those tasks.
