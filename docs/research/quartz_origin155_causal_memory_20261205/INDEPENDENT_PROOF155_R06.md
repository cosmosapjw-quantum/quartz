# R06 — Independent proof review of the four Origin155 claims

Status: **derived under the assumptions stated below**. This is an independent mathematical and source-level review, not a native implementation test, a scientific experiment, or a claim of training/game improvement. No scientific source, parent154 file, remote repository, model, or experiment was changed. The review inspected the finite-check source and its recorded output but did not rerun that author's verifier.

## Disposition

| Claim | Analytical disposition | Essential qualification |
|---|---|---|
| Coarse-feature loss is at least the smaller signed conditional mass | Valid; the bound is attained | The routing probability is in [0,1]; any auxiliary randomization is conditionally independent of the finer feature given the old feature |
| Mean/probability error radius with coefficients 1 and K | Valid; both coefficients are individually sharp | Common state space, probability normalization, TV = half the L1 difference, and a genuine bound on the fitted gains |
| Frozen-head CE curvature and simultaneous hinge step | Valid for the declared affine path | A nonnegative step, fixed legal supports/features/targets, the actual loss reduction, and the correct post-base-update comparator are required |
| Periodic revival exposure and local regret debit | Valid in the specified ordinal scope | A contiguous successful155 ordinal block of active nonterminal G/C calls; no bound for an arbitrary G/C subsequence or for different induced trajectories |

There is no mathematical defect in the current R01/R02/R05/R06/R07 author statements when read with their stated conditions. Three limitations must remain explicit: the first envelope event need not be a kink of the difference or its mean; exact-real certificates do not certify a rounded parameter update; and per-step comparison to a local base proposal does not order the independently trained G and P trajectories.

## 1. Conditional signed opportunity

Let X denote the old information and Y the additional pre-action information. Let m=m(X,Y) be an integrable conditional expected gain in a fixed execution contract. In this application its units are milliseconds and its sign convention is m = E[C_F-C_M | X,Y]. Define

\[
A=E[m_+\mid X],\qquad B=E[(-m)_+\mid X].
\]

Then A and B are finite almost surely, and E[m|X]=A-B. There are two equivalent, but linguistically distinct, ways of describing a randomized coarse gate:

1. d(X) in [0,1] is its X-measurable probability of choosing M.
2. D in {0,1} is the realized choice, with D conditionally independent of Y given X and d(X)=E[D|X].

In the second formulation, m is measurable with respect to (X,Y), so conditional independence gives

\[
E[Dm\mid X]=E[D\mid X]E[m\mid X]=d(A-B).
\]

The fine-information oracle chooses M when m>0 and earns A. Thus in either formulation

\[
E[m_+-Dm\mid X]
=A-d(A-B)
\ge A-(A-B)_+
=\min(A,B).
\]

The equality cases are complete. If A>B, set d=1; if A<B, set d=0; if A=B, every d in [0,1] has the same value. Strictly positive irreducible loss occurs exactly where A>0 and B>0. The claim concerns the oracle using the conditional means available under (X,Y); it is not an oracle observing the eventual realized execution noise.

The conditional-independence requirement is substantive. With X constant, equiprobable m=+1 and m=-1, and D=1{m>0}, the regret is zero while min(A,B)=1/2. Such a D has illegally used Y for the coarse-policy comparison. Likewise the restriction to [0,1] is needed: m=1 and d=2 give regret -1 < min(1,0).

For the warm/cold construction with gains a>0 and -b<0 and warm probability p, the value is exactly min(pa,(1-p)b), including zero at p=0 or 1. Same-sign variation of m alone has zero routing value. These facts are derived without assuming a finite state space, independent samples, or a stochastic revival policy.

The mathematical feature value is gross of observation and decision costs. It does not itself establish a net timing benefit, the causal availability of a proposed feature, or a common state distribution between policies. If feature collection alters the costs being compared, the gain must refer to the resulting declared execution contract, and its total acquisition cost must be charged separately.

## 2. Sharp robustness radius

Let p and q be probability distributions on a common finite state set. Zero-probability states are allowed. The same argument extends to countable or measurable spaces with the corresponding integrability and total-variation definitions. Write

\[
V_p(m)=\sum_i p_i(m_i)_+-\left(\sum_i p_i m_i\right)_+
=\min\left\{\sum_i p_i(m_i)_+,\sum_i p_i(-m_i)_+\right\}.
\]

### 2.1 Perturbing the means

The positive-part map is 1-Lipschitz, so both components of the last minimum change by at most

\[
E_p|m-\widehat m|=\sum_i p_i|m_i-\widehat m_i|.
\]

For arbitrary two-vectors x and y, |min(x)-min(y)| is at most the maximum componentwise difference. Applying that elementary inequality yields

\[
|V_p(m)-V_p(\widehat m)|\le E_p|m-\widehat m|.
\]

This establishes coefficient 1 directly; the apparent coefficient 2 obtained by separately perturbing the two positive parts in the original definition is unnecessary.

For sharpness take p=(1/2,1/2), m=(1,-1), and mhat=(1,-1+epsilon), with 0<epsilon<=1. The two values are 1/2 and (1-epsilon)/2, and the weighted absolute error is epsilon/2. Equality holds.

### 2.2 Perturbing the probabilities

Define TV(p,q)=1/2 sum_i |p_i-q_i|. If 0<=g_i<=K, then

\[
\left|\sum_i(p_i-q_i)g_i\right|\le K\,\mathrm{TV}(p,q).
\]

Indeed the positive and negative masses of p-q are equal to TV; the largest positive integral puts g=K on the positive part and g=0 on the negative part. When |mhat_i|<=K, both (mhat_i)_+ and (-mhat_i)_+ satisfy this bound. The minimum representation then gives

\[
|V_p(\widehat m)-V_q(\widehat m)|\le K\,\mathrm{TV}(p,q).
\]

The triangle inequality proves the proposed combined bound:

\[
\boxed{|V_p(m)-V_q(\widehat m)|\le
\sum_i p_i|m_i-\widehat m_i|+K\,\mathrm{TV}(p,q).}
\]

For probability sharpness take m=mhat=(-K,K), p=(1/2,1/2), and q=(1/2+epsilon,1/2-epsilon), where K>0 and 0<epsilon<=1/2. The value decreases from K/2 to K(1/2-epsilon), while TV=epsilon. Equality holds with zero mean-error term. Together with the first witness, no smaller uniform coefficient can replace either 1 or K while retaining the other term. K=0 is a degenerate case and does not itself establish sharpness.

Only the fitted gains need the stated K bound for this decomposition; the true gains may exceed K, with their discrepancy charged to the first term. K and the gain errors have time units, while TV is dimensionless, so the two terms have the same units as V.

### 2.3 Normalization and estimability

The numerical and statistical contracts must preserve the following distinctions.

- TV means half of L1. A different convention requires changing the coefficient.
- The vectors must represent probabilities on compatible states. Arbitrary unnormalized arrays can violate the result: p=(1,0), q=(1,1), m=mhat=(1,-1) give value difference 1 but K times half-L1 is only 1/2.
- If masks differ, a common union of states with explicitly defined fitted gains is required. Merely discarding different cells and keeping the old normalization changes the estimand.
- A learned residual estimate is not a certified error radius. The theorem is conditional on valid error and probability bounds.
- When p is unknown, the weighted error cannot silently be replaced by a q-weighted error. A uniform error radius is sufficient. Alternatively, for known bounded nonnegative epsilon_i, E_p epsilon <= E_q epsilon + (max epsilon-min epsilon) TV(p,q).
- NaN, infinity, negative probabilities, and an unenforced fitted-gain cap invalidate the advertised finite numerical input contract. Floating summation residuals are not covered by an exact-real probability identity unless they are accounted for.

The sufficient outer-purchase criterion V_q(mhat)-error_radius>cost is therefore valid only for a justified radius and a consistently priced outer observation decision. It does not change the inner routing threshold after the observation is already paid.

## 3. CE curvature, tied envelopes, and the actual rounded candidate

### 3.1 Fixed-support affine-logit theorem

For each root s let S_s be a fixed nonempty legal support, p_s a fixed normalized target on S_s, and z_s(t)=z_s+t u_s the actual affine logit path. All logits and directions are finite on their legal supports. Define the natural-log mean cross entropy

\[
f(t)=\frac1n\sum_{s=1}^n\left[
\log\sum_{a\in S_s}\exp(z_{sa}+tu_{sa})
-\sum_{a\in S_s}p_{sa}(z_{sa}+tu_{sa})\right]+L_V,
\]

where L_V is unchanged along the path. With pi_s(t)=softmax(z_s+t u_s), differentiation of the finite sums gives

\[
f'(t)=\frac1n\sum_s\left[\sum_a\pi_{sa}(t)u_{sa}-\sum_a p_{sa}u_{sa}\right],
\]

\[
f''(t)=\frac1n\sum_s\left[\sum_a\pi_{sa}(t)u_{sa}^2-
\left(\sum_a\pi_{sa}(t)u_{sa}\right)^2\right].
\]

For a random variable U in [l,r], the nonnegative product (U-l)(r-U) implies

\[
\operatorname{Var}(U)\le (E[U]-l)(r-E[U])\le (r-l)^2/4.
\]

Consequently

\[
0\le f''(t)\le L_{\rm dir}:=\frac1{4n}\sum_s
\left(\max_{a\in S_s}u_{sa}-\min_{a\in S_s}u_{sa}\right)^2.
\]

The coefficient 1/4 is attained by two equally probable endpoint directions. The bound is invariant under an arbitrary per-root common shift of u, as a softmax curvature bound should be.

For t>=0, integrating the curvature bound twice gives

\[
f(t)\le f(0)+a t+\tfrac12L_{\rm dir}t^2,\qquad a=f'(0).
\]

If a<0 and L_dir>0, every **0<=t<=-2a/L_dir** is certified nonincreasing. A strict sufficient-decrease margin follows from

\[
0<t\le -2(1-\sigma)a/L_{\rm dir},\quad 0<\sigma<1,
\]

which gives f(t)<=f(0)+sigma a t<f(0).

The lower bound t>=0 must not be omitted. With two logits z=(0,0), direction u=(1,0), and target p=(1,0), one has f(t)=log(1+exp(-t)), a=-1/2, and L_dir=1/4. The negative step t=-1 satisfies t<=4 but increases the loss. If L_dir=0, every u_s is constant on its legal support, so f is exactly constant and a=0. A computed negative a together with zero L_dir is inconsistent with this exact model and must not produce a division by zero or an accepted certificate.

Normalization is also necessary for the stated unweighted coefficient. For a fixed nonnegative target row with actual stored mass w_s=sum_a p_sa, the literal soft-target CE instead has the exact form

\[
f_s(t)=w_s\log\sum_a e^{z_{sa}+tu_{sa}}-\sum_a p_{sa}(z_{sa}+tu_{sa}),
\]

\[
f_s'(0)=w_sE_{\pi_s}u_s-\sum_a p_{sa}u_{sa},\qquad
f_s''(t)=w_s\operatorname{Var}_{\pi_s(t)}(u_s).
\]

The corresponding valid mean curvature bound is (1/(4n)) sum_s w_s range(u_s)^2. A zero-mass nonnegative row contributes zero CE and curvature. For example target (1,1), z=(0,0), u=(1,-1) has second derivative 2 while the unweighted claimed range bound is 1. The current author corollary correctly uses the actual stored mass, including small normalization residuals, instead of silently changing the target only for the certificate. Sample weights, CE scaling, log base, temperature, or a different reduction must likewise be carried into a and L_dir. In particular temperature-scaled logits require the direction after the same temperature transformation.

Frozen weights alone do not guarantee frozen features if dropout or mutable normalization buffers remain active. The theorem requires fixed feature values and an affine final-head path. A changing hidden network, legal mask, target, teacher, or value output needs a different argument. Illegal entries represented by -infinity must be omitted from the finite max/min and CE arithmetic; a finite masking sentinel must be handled according to the exact deployed loss rather than assumed to be an absent action.

### 3.2 First event of the tied maximum envelopes

For one root, let the nonempty legal action fibers define fixed class scores v_i=min_{phi(a)=i} qhat_a. Empty fibers are excluded. Set v*=max_i v_i, J={i:v_i=v*}, b_i=v*-v_i, and

\[
h(z)=\max_i(b_i+z_i)-\max_{j\in J}z_j.
\]

Its value is nonnegative because every j in J has b_j=0. If the reference values have physical units, an explicit conversion into dimensionless logit-margin units is needed before this addition; the proposed normalized game values are dimensionless.

Let

\[
M=\max_i(b_i+z_i),\quad A=\arg\max_i(b_i+z_i),\quad
N=\max_{j\in J}z_j,\quad B=\arg\max_{j\in J}z_j,
\]

and s_A=max_{i in A}u_i, s_B=max_{j in B}u_j. Among the initially active branches, a maximal-slope branch wins immediately to the right. Thus the right derivative is

\[
h'(z;u)=s_A-s_B.
\]

A branch with slope at most s_A cannot overtake the upper envelope's initial winning line M+t s_A at positive time. A branch with slope greater than s_A crosses it exactly at

\[
t_i=(M-b_i-z_i)/(u_i-s_A).
\]

Its numerator is strictly positive: an initially active branch could not have slope greater than the largest active slope. The same reasoning for the denominator gives (N-z_j)/(u_j-s_B) for j in J with u_j>s_B. Therefore

\[
\tau=\min\left(
\left\{\frac{M-b_i-z_i}{u_i-s_A}:u_i>s_A\right\}
\cup
\left\{\frac{N-z_j}{u_j-s_B}:j\in J,\ u_j>s_B\right\}
\right),
\]

with the empty minimum equal to infinity. Every finite candidate is positive, and for 0<=t<=tau both envelopes equal their initial winning affine lines. At t=tau the crossing branches agree, so the interval includes the endpoint. It follows that

\[
h(z+t u)=h(z)+t(s_A-s_B),\qquad 0\le t\le\tau.
\]

This correctly handles tied best classes and tied upper-envelope branches. An arbitrary selected subgradient is insufficient: v=(0,0,-1), z=(0,0,-1), u=(0,1,2) has exact right derivative 2-1=1, while selecting numerator branch 0 and denominator branch 1 gives the misleading value -1.

The name of tau matters. It is the exact first positive **event of either individual envelope**, after resolving the right-active slopes. It need not be the first kink of h itself. For v=(0,0), z=(1,0), u=(0,1), both envelopes switch at tau=1 but h is identically zero. Changes can also cancel when roots are averaged. Thus tau is a certified sufficient affine endpoint, not necessarily the largest affine interval of the hinge or its mean.

For a batch, take tau=min_s tau_s and b=mean_s h'_s. On that common interval the mean hinge is h(t)=h(0)+bt. Individual root slopes need not all be negative; b<0 suffices for strict mean decrease. With a<0, b<0, L_dir>0, and 0<sigma<1, any

\[
0<t\le\min\{\tau,-2(1-\sigma)a/L_{\rm dir}\}
\]

strictly decreases both declared batch losses in exact arithmetic. A zero step does not count as improvement. Failure to find such a direction is a rejected correction, not a failure of the theorem or an improvement result.

### 3.3 Source audit of the existing154 helper

The inspected `hinge_line_model` computes the correct active sets, maximal active slopes, and crossing ratios in O(number of classes). It validates nonempty finite input arrays and equal lengths. Its theorem is correctly limited to affine logits. However, its use of ordinary Python floats does not provide a certified numerical interval for tau or for the derived decrease.

Concrete gaps remain even when every input is finite:

- Finite inputs can overflow in the intermediate `vmax-v_i+z_i`. For example v=(1e308,-1e308), z=(0,0) has an overflowing value gap in IEEE-754 binary64. The helper does not check those intermediate results for finiteness.
- A positive crossing can underflow to zero. With v=(0,0), z=(0,-2^-1074), and u=(0,1e308), the exact crossing is positive but the ordinary binary64 ratio underflows. The final `assert endpoint>0` would reject such an input.
- Ordinary division can round a crossing upward. The rational crossing 1/10 is represented above its exact value in binary64. For v=(0,-1), z=(0,0), u=(10,0), tau=1/10 is the endpoint of h(t)=(1-10t)_+; using the rounded-up number as an exact-real endpoint extends past the affine segment.
- Equalities and active sets describe the rounded intermediate values. Near a tie they need not equal the active sets of exact arithmetic on the original represented inputs. Adding an ad hoc tie tolerance changes the hinge model unless that convention is explicitly part of the contract.

These are source-level and analytical observations, not claims that these extreme cases occurred in the experiment. The existing docstring and parent report correctly avoid claiming a floating-point enclosure. A safety factor can supply useful practical room but is not by itself a formal roundoff proof.

### 3.4 Required interpretation of the P acceptance/fallback

Let theta_B,t be the ordinary base-loss proposal made from the **current P trajectory** at training step t. It is the fixed comparator for that step's correction. The ideal theorem concerns theta_B,t plus a real-valued policy-head direction with all features and the value head fixed. A candidate obtained by float32 addition, casting, serialization, or reloading is a different finite object and must be evaluated as that object.

The actual implementation must make the following reviewable:

1. Preserve the complete theta_B,t comparator before trying the auxiliary correction. Compute its base loss and hinge on the frozen update batch with the same targets, masks, reductions, and deterministic feature evaluation used for the candidate. A stale pre-base-update loss is not this comparator.
2. Apply the proposed head update and any required deployment cast/serialization. Recompute the actual candidate's base loss and hinge. The ideal identity z_new=z_B+t u is not sufficient evidence after rounding.
3. Report the actual comparison `f_B,new <= f_B,local` separately from a predicted decrease. If an acceptance tolerance allows a positive difference, the result is a bounded tolerance increase, not literal nonincrease. Strict hinge reduction must also be evaluated on the actual candidate if strict progress is claimed.
4. On rejection, restore the exact theta_B,t model, including any modified buffers. If proposal construction changes optimizer state or leaves gradients that affect later steps, restore or clear those as required to make fallback a genuine ordinary base-step continuation. A nonfinite candidate or comparator must not be accepted.
5. Record rejection and fallback honestly. A positive mathematical step can cast to an unchanged head; then it supplies no observed strict improvement. Any model reloaded for downstream evaluation must be the accepted or fallback artifact actually checked.

The analytic result is a local training-batch property. Even if every correction passes its local comparator, the next P base step starts from a different point from the separately trained G model. No final training-loss ordering, held-out loss ordering, or game-strength ordering between independent P and G trajectories follows. Such comparisons require the prospective empirical evaluation.

At this review's cutoff, no155 P-step source had been supplied to this reviewer. The mathematical proposal and parent helper are reviewed; the actual float32 acceptance/fallback is **not yet implementation-verified**.

## 4. Deterministic ordinal revival and its local debit

The declared controller uses a separate successful155-query ordinal k starting at zero. Open resets it, step preserves it, each successful155 query advances it exactly once, and failed/legacy requests do not consume it. Terminal and forced/bare-arm successful155 queries do consume it. A due flag is e(k)=1{k mod16=0}. The proof below is conditional on implementation of precisely that ordinal contract; it does not independently verify the native counter.

For a contiguous successful ordinal block k,k+1,...,k+n-1 in one session, the exact number of multiples of16 is

\[
N_{\rm due}=\left\lfloor\frac{k+n-1}{16}\right\rfloor-
\left\lfloor\frac{k-1}{16}\right\rfloor,
\]

for n>0, where floor is mathematical floor, including at k=0. Hence floor(n/16)<=N_due<=ceil(n/16). Every block of16 consecutive ordinals contains exactly one due slot. If all entries in that block are active nonterminal G/C queries, the slot is eligible for revival; at most15 nondue queries can precede the next due slot.

An arbitrary subsequence of active G/C queries has no such guarantee. Let bare F consume every index divisible by16 and let G consume every other index. Infinitely many G queries occur, but none is due. Failed or legacy calls do not change the ordinal and therefore do not change this ordinal-count argument, though they can make wall-clock waiting arbitrarily long. A due event is an opportunity to admit memory; it does not guarantee a valid payload, capture, hit, or positive payoff.

At the same presented context, let d_t in {0,1} be the raw learned decision and d'_t=d_t OR e_t the active G/C decision. For conditional expected gain m_t, define the myopic routing regret R(d,m)=m_+-d m. Direct subtraction gives the exact identity

\[
R(d'_t,m_t)-R(d_t,m_t)=-e_t(1-d_t)m_t.
\]

Thus

\[
\sum_t\{R(d'_t,m_t)-R(d_t,m_t)\}
\le\sum_t e_t(1-d_t)(-m_t)_+.
\]

The right side is the sum over actual additional forced admissions. A due flag with d_t=1 is not an extra forced action. If (-m_t)_+<=K on the contexts under consideration, a contiguous eligible block has additional local regret at most K ceil(n/16). A bound on the fitted score alone does not establish this true-gain K bound. No random seed, Bernoulli exposure, independence, or propensity weighting is involved in this deterministic statement.

Because m_t is a conditional expected gain, this is an accounting bound for conditional expected local routing loss. It is not a pathwise bound on noisy realized CPU cost without an additional noise term or appropriate deterministic potential-cost definition. It also does not include extra overhead unless that overhead is incorporated consistently into the action gains; shared always-paid gate/header cost cancels only in the corresponding shared-prefix comparison.

Most importantly, both actions in each subtraction are evaluated at the same presented context. The bound does not compare two policies' different future state distributions. A direct counterexample is a two-state system: F in state S0 costs0 and keeps S0; one forced M costs1 and moves to S1; in S1 both F and M cost L>0 forever. The local debit at the forced action is1 and subsequent local gains are0, while the cumulative cost difference against never leaving S0 is 1+L(T-1). It is arbitrarily larger than the local debit. This example is a logical limitation, not a claimed Quartz behavior.

Native source review must separately check that the current ordinal determines due before increment, that success advances exactly once, that open/step/terminal/forced arms follow the contract, and that exhaustion is rejected before computation rather than wrapping. The controller counter is distinct from resident payload/LRU/tier/identity state, so a bypass can advance the former while preserving the latter.

## 5. Evidence boundary and reviewed identities

The author verifier separates exact-rational finite examples from float64 computations and explicitly reports no fits, native searches, or games. Its recorded output reports 9,375 R01 gate-choice cases, 3,125 mean-perturbation cases, 15,625 combined probability cases, two sharpness witnesses, 3,375 float64 curvature cases, 13,500 target-mass curvature checks, 36 literal-CE finite-difference checks, and 4,158 accepted joint-descent cases among 19,683 contexts. These are author-reported finite checks inspected by this reviewer, not an independent rerun or a replacement for the proofs above. Its positive maximum numerical curvature excess (approximately 4.93e-32) is admitted by the test tolerance, correctly illustrating that a finite float check is not a directed-rounding theorem. The final source-to-output SHA binding was checked; the author-preserved v0-to-final source changes were also inspected.

The review used these exact local source versions:

| Source | SHA256 |
|---|---|
| `origin155_build/R01.md` | `843b37e421122dfd10c2cec0ab7fa9077a2d65dedd130c9f1edf2b1806f3d908` |
| `origin155_build/theory_agent/THEORY155_AGENT.md` | `05bc83651927b57d374fd8592074ca07ab6ebccb0f35f7f7cf68a0b13748df8c` |
| `origin155_build/theory_agent/verify_theory155.py` | `5b949507d97b95f39d325feb6035d9b26143cada63da7aec6c330ef152a2a195` |
| `origin155_build/theory_agent/THEORY_CHECKS155.json` | `58601619628c3b326500bd9ec83dad8f86e8ceaddf6c875ef0e65eec74b39921` |
| `origin154_build/mutation_close_agent/mutation_reserve154.py` | `bc98addbeedd49e60ed60eb012477b665b0e93507b4e258c64bf3f279815cd7e` |
| `origin154_build/mutation_close_agent/MUTATION_CLOSE154.md` | `790a0a34be36792e88735a79473740a823b8993c9d5e70f8948f7e22ade2c9c9` |
| `origin155_build/native_agent/NATIVE155_DESIGN.md` | `4a41c5b1663f200cd059ece006de49393cd32a3ea8f5e5dd195d8c0c752003ca` |

The theory author may subsequently clarify wording; these hashes identify the reviewed snapshots. The remaining substantive implementation gate is the actual155 float32 P comparator/candidate/fallback behavior and the native ordinal semantics. Empirical net CPU benefit, generalization, and game strength remain separate unresolved experimental questions.
