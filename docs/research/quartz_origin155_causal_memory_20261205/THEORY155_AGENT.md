# Origin155: causal paid memory features and finite-step decision-aware learning

Status: direct conditional derivations. The companion verifier records finite-domain checks separately. Baseline: Origin154 HEAD `25db97642444e38c74facf7eca6fa0ad120a681f`. This work changes no154 source, plan, result or score. Cost quantities below are CPU-time quantities; CE, hinge and game utilities are dimensionless. No thermodynamic identity between these quantities is assumed.

The parent154 experiment supplies exact dormant evaluator payloads, a paid gate using family/dimension/cap, an observed fixed-logical memory CPU benefit, and a hinge/base-loss tradeoff. It also supplies the positive-part feature-value formula and the affine first-kink hinge operator. We reuse those foundations and add the following concrete mechanisms. Each result states its own assumptions; empirical generalization, game strength and runtime constants are assessed by prospective experiments.

## R01 — the signed-opportunity bottleneck of an old feature cell

**Candidate N155-R01.** Quantify the opportunity irreducibly hidden from every gate using the old feature cell, rather than calling the154 feature-value identity itself new.

Fix cheap pre-query information X=x. A finer causal feature Y has conditional probabilities p_y and conditional mean gain m_y=E[C_F-C_M|X=x,Y=y]. All expectations exist. Write

\[
A=\sum_y p_y(m_y)_+,\qquad B=\sum_y p_y(-m_y)_+,\qquad m=A-B.
\]

Any randomized gate measurable only in X chooses M with a single probability d in this cell. Its expected gain is d m, maximized at m_+. A gate allowed to use Y can achieve A by choosing M exactly when m_y>0. Hence the unavoidable opportunity loss of the best X-only gate is

\[
\inf_{0\le d\le1}\{A-dm\}=A-m_+=\min(A,B)=V_Y.
\]

Proof: if A>=B, maximize d(A-B) by d=1, leaving B; if A<=B, d=0 leaves A. This is an exact optimization over the declared feature-measurable gate class. In particular the information has strictly positive routing value exactly when both signed conditional gain masses are positive. For p=(1/2,1/2) and m_Y=(-1,1), every X-only randomized gate has gain0; a Y-aware gate has gain1/2. A feature that varies only the magnitude of same-sign gains has zero routing value.

For nested information X⊂(X,Y)⊂(X,Y,Z), conditional Jensen for the convex positive-part function gives nonnegative successive increments, and the increments telescope:

\[
E[(E[M|X,Y,Z])_+]-E[(E[M|X])_+]
=\{E[(E[M|X,Y,Z])_+]-E[(E[M|X,Y])_+]\}
+\{E[(E[M|X,Y])_+]-E[(E[M|X])_+]\}.
\]

This provides a feature-ranking target: estimate the *smaller signed opportunity mass* within old-input cells. It does not assign value to arbitrary feature variance. The optimality statement conditions on the same store-state distribution and excludes feature-purchase cost, which enters R02/R03.

## R02 — a sharp mean/probability error radius for feature purchase

**Candidate N155-R02.** Replace154's valid but loose factor2 mean-error bound with factor1, and include probability uncertainty explicitly.

Let V_p(m)=min(E_p m_+,E_p(-m)_+). For common p, the reverse triangle inequality applied to the154 absolute-value form gives

\[
|V_p(m)-V_p(\widehat m)|
\le\tfrac12\{E_p|m-\widehat m|+|E_p(m-\widehat m)|\}
\le E_p|m-\widehat m|.
\]

The factor1 is sharp: p=(1/2,1/2), m=(1,-1), mhat=(1,-1+e), 0<=e<=1 gives both sides e/2.

Now let q be an estimated probability vector, TV(p,q)=(1/2)Σ|p_y-q_y|, and |mhat_y|<=K. Both (mhat)_+ and (-mhat)_+ have range in[0,K], so their expectation changes by at most K TV. Since min is1-Lipschitz in the maximum norm,

\[
|V_p(m)-V_q(\widehat m)|
\le\sum_y p_y\epsilon_y+K\tau,
\quad |m_y-\widehat m_y|\le\epsilon_y,\quad TV(p,q)\le\tau.
\]

The probability coefficient is sharp with mhat=(-K,K), p=(1/2,1/2), q=(1/2+t,1/2-t): the value changes by Kt. Therefore a valid sufficient feature-purchase test is

\[
V_q(\widehat m)-\sum_y p_y\epsilon_y-K\tau>c,
\]

where c includes incremental feature acquisition, bookkeeping and second-decision CPU. If p is unknown, a uniform epsilon bound yields Σp epsilon<=epsilon_max; alternatively bound that weighted sum over the admitted probability set. Estimated residuals do not supply certified epsilon or tau automatically. The inequality prices an **outer** observation choice; after paying the observation, the inner F/M threshold remains m_y>0.

## R03 — observation can alter the runtime being observed

**Candidate N155-R03.** A read-only logical header can touch hardware caches and alter branch execution cost. Measure the complete observed pipeline rather than silently assuming physical neutrality.

On a common counterfactual input/store context define bare fresh cost C_F^0, post-observation branch costs C_F^o,C_M^o, header cost h, decision cost g, and inner action d∈{0,1}. Set m_o=C_F^o-C_M^o and b_F=C_F^o-C_F^0. Direct accounting gives

\[
C_F^0-[h+g+(1-d)C_F^o+dC_M^o]
=d m_o-h-g-b_F.
\]

The equality is pathwise when all terms describe the same counterfactual runtime context; with properly matched randomized measurements it also holds in expectation. It allows b_F to have either sign. A paid-header forced-fresh control measures h+g+b_F as one complete cost difference; a nested timer need not identify each physical contribution independently. If all pipelines genuinely pay the same observation prefix, that prefix can cancel in their direct comparison. It remains charged against a bare-F comparator.

No logical store mutation, counter advance, fingerprint change or LRU update is permitted in the header itself. Separate controller counters may advance under the frozen protocol. The implementation should include header/inference inside the query's CPU accounting and bind any evaluator fast state to the payload identity. This extends the154 paid-gate null control to a state-dependent observation with physical perturbation.

## R04 — cold-store acquisition as a finite-horizon investment

**Candidate N155-R04.** Preserve an initially costly memory action when its retained future reuse can repay the acquisition.

Consider a two-state model, cold C and warm W, with H queries including the present one. Bare F costs c and leaves a cold store cold. M in C costs c+s, s>=0, and installs one payload. At each interval it survives with probability p, conditionally independent with constant p. While present, M saves r>=0 against F. After loss the comparison policy uses F and never reacquires. Other control costs either occur in both comparators or are separately subtracted.

Purchasing memory now, then using it while present, has expected gain against all-F

\[
G_H=-s+r\sum_{j=1}^{H-1}p^j
=\begin{cases}-s+r\,p(1-p^{H-1})/(1-p),&p<1,\\-s+r(H-1),&p=1.\end{cases}
\]

Proof: the payload is present at the j-th subsequent query exactly when all j survival events occurred, with probability p^j. Linearity of expectation sums the savings. H=1 or p=0 leaves gain−s. With H=3,p=1,r=1,s=1/2, immediate gain is−1/2 but total gain is3/2.

Thus a gate trained only on immediate cost can repeatedly reject a cold acquisition whose stipulated future reuse has positive value. This is a constructive two-state example, not a universal impossibility statement. Quartz's real retention process, costs and opportunities need actual records. The prospective design may include a paid revival override and charge every warmup/acquisition; it must not relabel this long-horizon expression as an observed one-step training target.

## R05 — deterministic revival with explicit exposure and debit

**Candidate N155-R05.** The deployed proposal uses period16 and phase0 on a separate per-session query ordinal. The raw learned decision, revival due flag and actual decision remain separate.

For eligible active G/C query t, let d_t∈{0,1} be the raw learned decision and e_t=1{ordinal_t mod16=0}. The actual action is d'_t=d_t∨e_t. At a common presented context with conditional gain m_t, the increase in routing regret relative to d_t is exactly

\[
\Delta R_t=-e_t(1-d_t)m_t
\le e_t(1-d_t)(-m_t)_+.
\]

Summing produces an explicit debit ledger. If |m_t|<=K and n queries are a contiguous active-eligible G/C block in one session, the schedule exposes at most ceil(n/16) forced slots and at least one slot in any16-query block, so added local regret is at most K ceil(n/16). No random-seed probability is required.

The ordinal also advances on other successful155 queries; terminal queries can consume a due slot while taking no admission action. Therefore the waiting bound applies only to a contiguous **active-eligible** G/C block without open/reset. An arbitrary sparse subsequence need not see a forced slot: bare F can consume all multiples of16. The general quantity is the actually logged exposure count Σ1{eligible_t and due_t}. A revived store must still meet exact identity/admissibility checks. Across different policy-induced future store states, end-to-end cost must be measured; the local bound does not replace that experiment.

For comparison only, an independent Bernoulli epsilon override would have conditional extra regret at most epsilon E[(1-d)(-m)_+] and P(no exposure in n)=(1-epsilon)^n. Those stochastic statements are **not** attached to the deterministic native schedule or a reused fixed logical-search seed.

## R06 — computable directional curvature of a policy-only correction

**Candidate N155-R06.** Older protected-gradient projections are reused. The new specific certificate uses the exact softmax curvature along a frozen-feature policy-head direction.

For n training states, let z_s(t)=z_s+t u_s be legal-action logits along an affine correction. Targets p_s are fixed probability vectors on the same legal support. Freeze hidden features and the value head. The mean base loss is CE plus unchanged value MSE:

\[
f(t)=\frac1n\sum_s\left[\log\sum_a e^{z_{sa}+t u_{sa}}-\sum_a p_{sa}(z_{sa}+t u_{sa})\right]+L_V.
\]

Differentiating finite sums yields

\[
f'(t)=\frac1n\sum_s\left(E_{\pi_s(t)}u_s-E_{p_s}u_s\right),\quad
f''(t)=\frac1n\sum_s\operatorname{Var}_{\pi_s(t)}(u_s)
\le L_u:=\frac1{4n}\sum_s(\max_a u_{sa}-\min_a u_{sa})^2.
\]

The variance bound follows from (U-u_min)(u_max-U)>=0: Var(U)<= (E U-u_min)(u_max-E U)<=range²/4. Integrating the upper second derivative gives f(t)<=f(0)+a t+(L_u/2)t², a=f'(0), for t>=0. Thus a<0 and0<t<=−2a/L_u certify nonincrease; t<=−2(1−sigma)a/L_u certifies f(t)<=f(0)+sigma a t for0<sigma<1. If L_u=0, every direction is a per-state common-logit shift, f is constant and a=0.

This is a calculable scalar bound for the declared policy-head path. An arbitrary whole-network parameter step need not be affine in logits. Orthogonality alone also fails to give finite-step safety: f(x,y)=(x²+y²)/2 at(1,0), direction(0,1) has zero first derivative but increases by t²/2. The general projection concept and finite-step guards already exist in the history; the new connection is the explicit range-based softmax curvature.

**Stored-target mass corollary.** A float32 target row that was normalized can have stored row sum s_s=Σ_a p_sa slightly different from1. More generally fix any nonnegative target row with s_s>=0 and use the actual loss f_s(t)=s_s logsumexp(z_s+t u_s)−p_s·(z_s+t u_s). Then a_s=s_s E_pi u_s−p_s·u_s and f_s''=s_s Var_pi(u_s), so the valid directional bound is L_u=(1/4n)Σ_s s_s range(u_s)^2. A zero-mass row contributes zero CE and zero curvature. The same integration proof applies. The guard must use the actual stored targets, not renormalize targets only for certification while optimizing a different loss.

## R07 — intersect the CE-safe segment with the hinge's first event

**Candidate N155-R07.** Use the154 tied-active-set operator to construct a simultaneous finite step.

For each state let b_i=v*−v_i and J be its best reference classes. The hinge is h_s(z)=max_i(b_i+z_i)−max_{j∈J}z_j. Along z_s+t u_s its right derivative at zero is max_activeUpper u−max_activeBest u. Let tau_s be the first envelope switch computed from the154 exact crossing ratios; use tau=min_s tau_s. Then average h(t)=h(0)+t h'(0) on0<=t<=tau.

This tau is the first event of either envelope, which can precede a visible kink of the difference or its batch average because changes can cancel. For v=(0,0), z=(1,0), u=(0,1), both envelopes change at tau=1 while h is identically0. Thus the event gives a conservative guaranteed affine segment, not a claim that the hinge must kink there.

If the CE slope a<0 and the averaged hinge right derivative b<0, choose

\[
0<t\le\min\left\{\tau,\frac{-2(1-\sigma)a}{L_u}\right\},\quad0<\sigma<1.
\]

Then f(t)<=f(0)+sigma a t<f(0) and h(t)=h(0)+b t<h(0). Both statements concern the declared frozen batch and unchanged value head. If there is no joint descent direction, retain the ordinary base-step checkpoint and record the rejected attempt and all compute.

One concrete parameter-direction search starts from the negative auxiliary gradient and adds a primary-gradient component only when needed to obtain a<0; direction generation may reuse historical projection machinery. The certificate evaluates the resulting direction rather than assuming projection is enough. Apply after a base-loss-only SGD proposal from the current P weights: theta_B,t is the local comparator. If accepted P weights feed the next update, this does not imply domination of an independently evolving G trajectory or any held-out comparison. A float implementation must validate the serialized/cast candidate's observed losses and retain fallback; exact-real arithmetic does not itself enclose floating-point rounding. No validation/test state is used for update acceptance.

## R08 — counterfactual cost coverage is separate from revival

**Candidate N155-R08.** Use the paid gate's logged propensity to expose which immediate F/M cost labels are identifiable from selected-only observations, and preserve paired acquisition where they are not.

At a fixed pre-action context, suppose action A=1 selects M with probability e∈(0,1), independent of potential costs conditional on context. With observed branch cost C_A,

\[
\widehat m_{\rm IPW}=\frac{(1-A)C_A}{1-e}-\frac{A C_A}{e}
\]

has conditional mean C_F-C_M (or the corresponding conditional expected difference for random costs). For fixed costs its variance is C_F²/(1-e)+C_M²/e−(C_F-C_M)². This follows by summing its two possible values, and shows the cost of near-degenerate selection probabilities.

The proposed deterministic revival schedule does not supply randomized propensities. Even a one-sided Bernoulli revival floor would leave raw-admit states with e=1. At those states the unchosen F cost is not observed: two otherwise identical finite potential-outcome tables with different C_F have the same observed M cost. This standard positivity issue motivates dedicated paired F/M acquisition with matched causal store context; it is not a new universal no-go result.

The actual155 design should retain paired acquisition and full paid process receipts. Historical154 state-feature fields that were never logged cannot be reconstructed from future query outcomes and labeled causal. Old data can supply a coarse prior or separate context score; new header-conditioned training requires actual pre-query headers. Shared observations, repeated windows and coupled states stay identified rather than counted as independent evidence.

## R09 — normalized two-timescale eligibility as a change feature

**Candidate N155-R09.** The154 single decay idea is extended to a concrete fast-minus-slow, bounded, paid pre-query feature.

For already observed demand u_t∈[0,1], define

\[
f_{t+1}=\rho_f f_t+(1-\rho_f)u_t,\quad
\ell_{t+1}=\rho_\ell\ell_t+(1-\rho_\ell)u_t,
\quad0\le\rho_f<\rho_\ell<1.
\]

Starting f_0=ell_0=u_0 and changing to constant demand v gives

\[
f_t-\ell_t=(v-u_0)(\rho_\ell^t-\rho_f^t).
\]

This follows by solving each first-order affine recurrence. The sign follows the demand change, the difference decays to0 at steady state, and each trace remains in[0,1] by convexity. Thus occupancy and recent change can be represented separately. When0<rho_f<rho_ell<1, the continuous peak time of rho_ell^t−rho_f^t is log(log(rho_f)/log(rho_ell))/log(rho_ell/rho_f); the discrete maximum is at the neighboring nonnegative integers.

The trace at query t must use observations through t−1. Any current exact-key peek used to define u_t is paid and incorporated only according to the frozen protocol. The controller trace is separate from evaluator identity and resident LRU. This is a mathematical feature proposal inspired by eligibility and complementary memory timescales; it is not an implementation of spiking neurons, CTM or CMM. Native historical timing traces may use a different frozen update law; they must retain their actual names/units instead of being silently equated with this normalized demand construction.

## R10 — a typed residual that preserves class probability mass

**Candidate N155-R10.** Repair the explicit154C09 limitation that arbitrary within-class residuals alter class mass.

For action fibers A_i={a:phi(a)=i}, define

\[
\ell_a=z_i+r_a-\log\sum_{b\in A_i}e^{r_b},\qquad a\in A_i.
\]

Then Σ_{a∈A_i}exp ell_a=exp z_i, so the total typed softmax probability of class i is exactly softmax_i(z), independently of r. With r=0 this reduces to z_i−log|A_i|. Adding a constant to every r within a class is a gauge; fixing Σ_{a∈A_i}r_a=0 leaves |A|−|I| within-class degrees of freedom.

Every finite typed-logit vector ell can be represented: choose z_i=logsumexp_{A_i} ell, and r_a=ell_a−mean_{A_i}ell. Substitution reconstructs ell exactly. Thus the parameterization preserves a chosen class marginal while supplying a normalized conditional distribution within each class. It differs from154C09's additive zero-sum coordinates by the per-fiber log-partition compensation.

Use stable per-fiber logsumexp in a future implementation; cost is O(|A|), and singleton fibers add no effective degree of freedom. A real native collision witness remains required before training efficacy is tested. The alias-free154 panel provides no such efficacy evidence. This reserve provides a model/decoder construction for a later compatible experiment.

## Literature use and epistemic boundaries

Hay, Russell, Tolpin and Shimony (2012), *Selecting Computations: Theory and Applications*, grounds computation selection in a metalevel statistical decision problem rather than simply accumulating reward from all simulations: https://proceedings.mlr.press/r10/hay12a.html . Sezener and Dayan (2020), *Static and Dynamic Values of Computation in MCTS*, formalizes computation value through effects on eventual action choice: https://proceedings.mlr.press/v124/sezener20a.html . We use those objectives; their global policy results are not assumed for this neural MCTS implementation.

Mattar and Daw (2018), *Prioritized memory access explains planning and hippocampal replay*, derives a need-times-gain view of value-computation scheduling: https://www.princeton.edu/~ndaw/md18.pdf and doi:10.1038/s41593-018-0232-z. Here retention opportunity, conditional routing gain and paid access are separately observable hypotheses; a neural replay model is not equated with a cache.

Sakana's CTM/CMM/Plastic CTM descriptions distinguish temporal activity, short/long-term states and fast-weight adaptation: https://pub.sakana.ai/ctm/ , https://arxiv.org/abs/2610.07907 , https://pub.sakana.ai/cmm/ . That motivates separating controller traces from exact evaluator payload identity. Plastic evaluator state would need identity binding or cache invalidation. These155 deductions are direct mathematical adaptations, not claims of biological fidelity or literature-derived Quartz performance.

## Coding handoff

Core: fused read-only header, fully paid native gate, explicit deterministic revival, matched paired acquisitions and independent fresh evaluation. R01/R02/R03 specify feature/cost estimands. R04/R05 specify acquisition and controller-state scopes. R06/R07 specify a possible policy-only correction after ordinary baseline updates. R08 preserves the actual causal provenance of new training labels. R09/R10 are explicit reserve constructions unless the root's prospective contract admits them. All code must log proposed/raw/forced/actual decisions and counts, preserve source identities, and separate stage completion from empirical performance credit.
