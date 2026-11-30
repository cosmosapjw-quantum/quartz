# Origin100: operational memory and information control

## Scope, inputs, and status

This independent theory packet extends Origin99's resident two-arm readout and uses the supplied MQFT handoff as authenticated historical research input. Source files and SHA-256 identities are listed in `THEORY_CHECKS100.json`. The target is a separate metacontroller acting on an existing MCTS: preserve already paid legal/proof-admissible information; decide whether to buy more computation; choose how much old information to retain. Controller estimates and game-tree values are different mathematical objects.

The following statements are **derived** under their explicit assumptions. Finite checks are **numerically checked**, with exact rational arithmetic where possible. Their implementations in this packet are reference calculations; production integration and prospective game performance are separate obligations. Literature is used for context and established variational constructions. No new universal native-PUCT law or priority claim is made.

The payoff convention here is signed actor payoff `Y in [-1,1]`. If an experiment uses score `(Y+1)/2`, it must transform both payoff differences and the call price consistently. The net utility target is `U=Y-lambda*(C_root+C_future_own)` under a frozen evaluator and declared continuation policy. Already incurred root cost is common to alternatives in the same paid snapshot and cancels in their comparison. New computation cost and readout CPU overhead do not cancel. Algorithmic temperature `tau` has utility units; neither `tau` nor the dimensionless inverse temperature is identified with a physical `k_B T`.

### Handoff correspondence

| Handoff result | Retained mathematical content | Origin100 construction |
|---|---|---|
| P02/P03 startup memory | In the declared reinforced discovery model, the initial successful batch can leave a limiting distribution even when its normalized duration vanishes. | Preserve old/new sufficient statistics and explicit startup features; calibrate retention from actual Quartz continuation labels. P02's generator is not substituted for native PUCT. |
| P04 native transfer | Its probability bound concerns stochastic frozen-wave softmax with bounded returns and fixed normalized priors. | Use direct bounded-return inequalities below, which require no sampling-law transfer. |
| Q02 paid-safe omissions | Enlarging an admissible readout set improves the maximum of an exact conditional value function; estimated rankers still need validation. | Reuse paid-safe candidates without new leaf queries, with a learned, cost-aware ranking rule and unchanged proof mask. |
| Q03 failed additional four backups | Increasing empirical incumbent Q after forced computation did not improve the declared development utility. | Preserve that failure and separate paid readout, memory retention, and the buy/stop decision. The old Q03 policy is not reactivated. |

## 1. A discounted resident readout and an exact skip certificate

At a quiescent root let action `a` have `n_a>=0` prior backed visits and signed sum `w_a`, with `|w_a|<=n_a`. Purchase exactly `k>0` new backed visits to each of two actions `b,r`. Their new signed sums are `s_a in [-k,k]`. Visits and physical evaluator calls remain separate receipts: terminal/cached visits need not produce evaluator calls.

For a fixed common discount `delta>=0`, define

\[
q_a(\delta)=\frac{\delta w_a+s_a}{\delta n_a+k},\quad
L_a(\delta)=\frac{\delta w_a-k}{\delta n_a+k},\quad
U_a(\delta)=\frac{\delta w_a+k}{\delta n_a+k}.
\]

The denominator is positive, and boundedness gives `L_a<=q_a<=U_a` pathwise. No independence, stationarity, distributional approximation, or sampling probability is used. For `n_a>0`, writing `q_old=w_a/n_a` and `q_new=s_a/k`,

\[
q_a(\delta)=\alpha_a q_{old,a}+(1-\alpha_a)q_{new,a},\qquad
\alpha_a=\frac{\delta n_a}{\delta n_a+k}.
\]

Thus `delta=0` is incremental-only, `delta=1` is ordinary pooled memory, and intermediate discounts are actual changes in information retention.

**Proposition 1 (pathwise readout certificate).** If `L_b(delta)>=U_r(delta)`, no possible bounded next batch can make the strict readout choose `r` over `b`. If the two arms use fixed, possibly different, proof clamps `c_a(x)=max(lo_a,min(hi_a,x))`, the sufficient condition is

\[
c_b(L_b(\delta))\ge c_r(U_r(\delta)).
\]

Proof: each clamp is monotone, hence `c_b(q_b)>=c_b(L_b)>=c_r(U_r)>=c_r(q_r)`. A tie preserves the incumbent by the stated rule. This certifies only the final readout of this bounded option. Skipping the option preserves subsequent game paths only when no later decision reuses the mutated tree, the continuation/evaluator is deterministic under the same state and seed, and the incumbent/tie policy is unchanged.

For the unclamped comparison, multiplication by the positive denominators gives the exact polynomial criterion

\[
P(\delta)=\delta^2(w_b n_r-w_r n_b)
+\delta k(w_b-w_r-n_b-n_r)-2k^2\ge0.
\]

The minimum of this quadratic on a closed interval is found from its endpoints and, when its quadratic coefficient is positive and the vertex is interior, the vertex. This supplies a constant-time certificate valid for every discount in a specified interval. Since `P(0)=-2k^2`, the unclamped certificate cannot hold uniformly on an interval containing zero. This is a property of this particular bounded-return certificate, not an impossibility result about information use. Fixed proof clamps can still certify at zero.

Action-specific clamps must be applied **before** comparing the bound values. Raw order need not survive different clamps: raw lower/upper values `0.8>0.7` can become `0<0.7` under `b` upper clamp zero. For interval-discount certificates with clamps, split the discount interval at solutions of `(delta*w ± k)/(delta*n+k)=lo,hi`; each resulting comparison is constant, linear, or quadratic after multiplication by positive denominators. The proposed first implementation uses fixed discounts `0,1/4,1/2,1` and directly clamps each bound.

Floating arithmetic is a separate obligation. A fixed `1e-10` margin is a practical guard, not a global roundoff proof. A conservative implementation may compute outward-rounded interval bounds, or decline to skip when its computed difference is close to zero. Wrong tie handling can invalidate path equivalence even if the algebra is exact.

## 2. Memory calibration that allows biased and correlated predictions

Let `X_o` and `X_f` be old and fresh predictors of the **same** target `T`. `T` may be a declared continuation utility or a paired action-utility gap. Put `e_o=X_o-T`, `e_f=X_f-T` and assume finite second moments. Define

\[
A=\mathbb E e_o^2,\quad B=\mathbb E e_f^2,\quad
C=\mathbb E(e_o e_f),\quad D=A+B-2C=\mathbb E(e_o-e_f)^2\ge0.
\]

For retention `alpha in [0,alpha_max]`, the mixed predictor has risk

\[
R(\alpha)=\alpha^2 A+(1-\alpha)^2B+2\alpha(1-\alpha)C
=B+2\alpha(C-B)+\alpha^2D.
\]

**Proposition 2 (optimal retention within the declared family).** For `D>0`, the risk-minimizing coefficient is

\[
\alpha_* =\operatorname{clip}_{[0,\alpha_{max}]}\frac{B-C}{D}.
\]

For `D=0`, the predictors have equal errors almost surely and every coefficient has the same risk. This follows from the nonnegative quadratic and projection of its unconstrained vertex onto the interval. A deterministic convention, e.g. `alpha=0`, resolves that degenerate case. No unbiasedness or independence assumption is needed.

In variance/bias notation,

\[
A=v_o+b_o^2,\quad B=v_f+b_f^2,\quad
C=\operatorname{Cov}(e_o,e_f)+b_o b_f.
\]

Consequently the numerator is `v_f+b_f^2-cov-b_o*b_f` and the denominator is `v_o+v_f-2cov+(b_o-b_f)^2`. The often used formula omitting fresh bias is valid only when `b_f=0`. Both errors can be biased in adaptive native search.

With `n>0,k>0` and `delta in [0,1]`, set `alpha_max=n/(n+k)`. Inverting the mixture yields

\[
\delta_* =\frac{k\alpha_*}{n(1-\alpha_*)}\in[0,1].
\]

An empirical version uses nonnegative, normalized family weights in the three second moments. It exactly minimizes the weighted empirical squared loss, even when rows are dependent. Generalization requires family-separated fit/validation; repeated states, duplicate continuations, and identical game paths do not become independent evidence. Effective visit counts must not be substituted for family sample size. If `n` varies, a common `alpha` and common `delta` define different model classes; implement the chosen class explicitly.

For ranking, calibrate the **action gap** rather than two independent arm errors when paired labels are available. If the true conditional advantage is `g>0` and a gap estimate has mean-square error `M`, then a wrong-sign recommendation implies squared error at least `g^2`, giving `Pr(wrong sign)<=M/g^2`. This explains why gap prediction can affect decision quality while preserving the exact assumption on the target. Better empirical MSE alone does not establish held-out payoff improvement.

## 3. A cost-aware Gibbs metacontroller and its error bound

Let `c` range over finitely many legal computational options, including `STOP`, paid-readout variants, and resident purchases. At context `x`, let `U_c(x)` be the conditional utility **increment** versus the incumbent under the declared continuation policy. Set `U_STOP=0`. Let `pi_c(x)>0` be a normalized proposal prior derived from authenticated historical evidence, and `tau>0` an explicitly recorded utility scale.

For a controller law `p`, consider

\[
F(p)=\sum_c p_c\widehat U_c-\tau D_{KL}(p\Vert\pi).
\]

**Proposition 3 (variational identity and robustness).** Define `Z=sum pi_c exp(Uhat_c/tau)` and `p*_c=pi_c exp(Uhat_c/tau)/Z`. Direct substitution gives

\[
\tau\log Z-F(p)=\tau D_{KL}(p\Vert p_*).
\]

Hence `p*` is the unique maximizer on the simplex. If `|Uhat_c-U_c|<=epsilon` for all options, and `c*` is a true utility-maximizing option, then

\[
U_{c_*}-\sum_c p^*_c U_c
\le 2\epsilon+\tau\log(1/\pi_{c_*}).
\]

To prove the second claim, compare `F(p*)` with the point mass at `c*`: `E_p* Uhat >= Uhat_c* -tau log(1/pi_c*)`, because `KL(p*||pi)>=0`. Replace the two estimated utility terms by true utilities, losing at most `2epsilon`. The bound exposes both calibration error and the price of suppressing a useful mutation in the proposal prior. A positive prior floor is therefore computationally useful; it is not evidence that a failed candidate is good.

For an arbitrary prior with zeros, the same statement holds only on its support; an excluded option cannot be rediscovered by this Gibbs update. Stable implementation uses `log pi + Uhat/tau` and log-sum-exp. Sampling probabilities are proposal weights, not posterior probabilities that an option is best. Reusing a historical datum changes neither its identity nor its number of independent observations.

This is a decision-theoretic free-energy construction consistent with the statistical-mechanical frame and information-theoretic bounded rationality [L1]. It does not alter MCTS backup physics. Prices of physical calls and CPU time must be separately declared in `Uhat`; KL regularization cannot replace measured resource costs. A deterministic argmax of `log pi+Uhat/tau` is a distinct controller and should be labeled and tested as such.

## 4. Predictive information, value of computation, and integration ablations

Let `Theta` denote a latent variable sufficient to determine action utility `u_a(Theta)`, with a coherent conditional probability law given the paid record `F`. A prospective computation returns `Z`. The Bayes one-step value of information is

\[
\mathrm{VOI}=\mathbb E_Z\max_a\mathbb E[u_a\mid F,Z]
-\max_a\mathbb E[u_a\mid F].
\]

It is nonnegative by conditional Jensen and the tower property. If every utility lies in an interval of length `L`, then, writing `p_Z` and `p` for posterior/prior laws of `Theta`,

\[
\mathrm{VOI}\le L\,\mathbb E_Z\mathrm{TV}(p_Z,p)
\le L\sqrt{I(\Theta;Z\mid F)/2}.
\]

For each `Z`, the increase in the maximum expected utility is no larger than `max_a int u_a(dp_Z-dp)`, bounded by `L TV`; then apply Pinsker and Jensen. A known computation cost `kappa` must be subtracted. The bound applies to the specified probabilistic model, not to an uncalibrated uncertainty heuristic.

For two actions let the posterior-mean utility gap after computation be `M_Z`, with current gap `m=E_Z M_Z`. The identity `max(u,v)=(u+v+|u-v|)/2` and the tower property give

\[
\mathrm{VOI}=\tfrac12(\mathbb E|M_Z|-|m|).
\]

If the **preposterior mean gap** is Gaussian `M_Z~N(m,s^2)`, then

\[
\mathrm{VOI}=s\phi(|m|/s)-|m|\Phi(-|m|/s),
\]

with continuous value zero for `s=0`. Here `s` is the uncertainty in how the computation will change the posterior mean. It is not the posterior uncertainty of the action value and not `1/sqrt(native_visits)`. Historical frozen computations and continuation labels can train an explicitly approximate predictor of this quantity. Direct utility prediction is an appropriate alternative when that distribution is poorly calibrated [L2].

This formalizes a useful FEP-inspired epistemic channel while allowing an explicit discrimination test: information gain can be high and decision value zero when `Theta` shifts all action utilities equally. Such a computation teaches the controller something but cannot change the optimal action. Use task-relevant gap information rather than generic state entropy as the purchase target. The EFE literature contains materially different definitions and approximation assumptions [L3,L4]; this construction declares its own coherent joint model rather than treating every free-energy expression as equivalent.

For an integration ablation, split the paid context into `X` (counts, mean values, prior, proof mask) and `Z` (startup/order/memory or cross-arm interaction features), and predict a held-out outcome `Y` such as the signed paired advantage. Denote the true conditional laws by `p_f(Y|X,Z)` and `p_b(Y|X)`, and their fitted approximations by `q_f,q_b`, assumed strictly positive wherever the true conditional law is positive. All expectations and logarithms below are finite. Then

\[
\mathbb E\log\frac{q_f(Y\mid X,Z)}{q_b(Y\mid X)}
=I(Y;Z\mid X)-\mathbb E D_{KL}(p_f\Vert q_f)
+\mathbb E D_{KL}(p_b\Vert q_b).
\]

The proof inserts and subtracts `log p_f` and `log p_b`. Thus a family-held-out full-versus-baseline log-score gain tests the incremental predictive value of the additional variables. It does not by itself isolate interactions. Its numerical value combines true conditional information and model calibration differences. It must be tested alongside utility and physical cost. It is not the geometric IIT quantity `Phi_G=min_{q in disconnected manifold} KL(p||q)`, whose constraints and causal interpretation are different [L5]. If joint features fail, retain useful marginal features and mutate the interaction structure instead of suppressing the entire motif.

## Executable discrimination and implementation contract

`verify_theory100.py` checks the discounted polynomial with exact fractions; bounded future sums and action-specific clamps; the biased/correlated memory optimum against an exact grid; Gibbs variational and robustness identities; Gaussian VOI against independent quadrature; finite correct-model VOI bounds; and the predictive log-score decomposition. `THEORY_CHECKS100.json` records tested ranges, residuals, input identities, seed, and code hash. Wolfram Language independently returned `{0,0}` for the guard-polynomial residual and memory derivative; its initial context call timed out, while the evaluator call succeeded.

The coding interface should carry `(n,w)` for both arms, the actual incremental backed sums, `k`, a fixed `delta`, original arm ordering and tie rule, each action's unchanged proof interval, evaluator-call deltas, and optional detailed audit snapshots. Candidate selection must happen from paid state and frozen model parameters; arena labels must not influence it. Fit memory and interaction coefficients by family, freeze them before prospective comparisons, and count evidence once. Lean sufficient-statistic implementation should be compared with the audited Origin99 path before claiming CPU gains.

The four mathematical routes have reached usable construction checkpoints. New game-performance claims remain conditional on the parent campaign's actual held-out experiments. No strong no-go result is proposed, and no closed MQFT node is reopened.

## Primary literature and exact use

Search date: 2026-12-01 KST. Exa, SciSpace, and Parallel were actually used; the following primary URLs were opened or returned with substantive equations. Full abstracts/excerpts are not reproduced here.

- **L1.** Ortega, Braun, Dyer, Kim, Tishby, *Information-Theoretic Bounded Rationality*, arXiv:1512.06789, especially finite free-energy functional and Gibbs optimizer (equations 17–19). https://arxiv.org/abs/1512.06789 . Our exact error bound is derived above rather than attributed to that source.
- **L2.** Sezener and Dayan, *Static and Dynamic Values of Computation in MCTS*, UAI/PMLR 124 (2020), arXiv v2 2020-11-19; definition of VOI and distinction between static/dynamic computation value. https://arxiv.org/abs/2002.04335 . Its optimality hypotheses are not assumed for deterministic Quartz NNUE visits.
- **L3.** Millidge, Tschantz, Buckley, *Whence the Expected Free Energy?*, Neural Computation 33(2), 2021, sections 3–4. https://direct.mit.edu/neco/article/33/2/447/95645/Whence-the-Expected-Free-Energy . Distinguishes VFE/EFE objectives and epistemic terms.
- **L4.** Champion, Bowman, Markovic, Grzes, *Reframing the Expected Free Energy: Four Formulations and a Unification*, arXiv:2402.14460. https://arxiv.org/html/2402.14460 . Checks compatibility of preference distributions and generative-model marginals; motivates distinct notation for outcome likelihood and preferences.
- **L5.** Oizumi, Tsuchiya, Amari, *Unified framework for information integration based on information geometry*, PNAS 113(51), 2016, equations 10–16. https://www.pnas.org/doi/full/10.1073/pnas.1603583113 . Its geometric integration uses disconnected-model constraints; predictive interaction ablation is a different measurable object.
- **L6.** Dam et al., *Monte-Carlo Tree Search with Uncertainty Propagation via Optimal Transport*, ICML/PMLR 267, 2025. https://proceedings.mlr.press/v267/dam25c.html . Gaussian node distributions and Wasserstein backup are a recent distinct route, appropriate for future uncertainty-backup ablations. This campaign retains native backup and does not import that paper's asymptotic convergence claim.
- **L7.** Hay, Russell, Tolpin, Shimony, *Selecting Computations: Theory and Applications*, arXiv:1207.5879 (UAI 2012). https://arxiv.org/abs/1207.5879 . Connects the meta-level choice to Bayesian selection rather than cumulative reward during computation. SciSpace independently located this and L2; Parallel located the cognitive metareasoning literature. Search-result timestamps inconsistent with primary records were not used.

The 2025/2026 search also returned Bayesian offline-MBRL and Gaussian best-arm abstention papers. They were not used as theorem dependencies because their environment and sampling assumptions are different. No broad claim that the present constructions are novel follows from this bounded search.

## R6 correction: distinguish information and interaction ablations
The independent reviewer constructed an additive-logit example with I(Y;Z|X)=0.13081203594113697>0 and no interaction. Therefore the preceding conditional-MI identity is used only for an added-variable ablation. For additive and joint models receiving identical(X,Z), E log(q_joint/q_add)=E KL(p||q_add)-E KL(p||q_joint). The experiment keeps variables/pool/cost fixed and changes explicit feature products. A positive score gain then supports the richer predictive representation, subject to calibration and sample uncertainty. The Gaussian preposterior gap is a moment approximation for bounded game payoffs; the finite coherent VOI inequality remains exact. REVIEW_THEORY100.md and independent_checks.py preserve the evidence.
