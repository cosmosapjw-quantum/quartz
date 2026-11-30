# Origin94: common-law value, net-risk and change-event control

2026-11-30 Asia/Seoul. Selected contribution: R4 construction, R5 derivation and
bounded R7 reference checks. Parent integrates the full R1–R10/C1–C10 cycle.

## Input identity and retained target

The user-supplied `QUARTZ_FRG_THEORY_HANDOFF_20261130(1).zip` has SHA-256
`646631200349b8f56ee065ebade70b3384db519ca0e00410b4ff4a7c31347b31`.
Read: MAIN_BODY, QUARTZ_THEORY_CONTRACTS, BO_FRG_PRELUDE,
CONTROL_QUOTIENT_THEORY, JOINT_LAW_OCCUPANCY_AND_EXPERIMENTS, plus reproduce
entrypoint and its usage contract. FRG here means **Filtered Relational Geometry**.
Its source pin is Origin93 C04 `c49e7538703ac1f163bdd1079a38a5ec975772ef`;
the new cycle's parent is completed Origin93
`b88f087ec5c432013ddb5bfbf316dea31a96ed14`. That difference is an input-date
difference, not a reason to discard either source. Native/source reconciliation
belongs to the parent's current source inspection.

The protected objective is signed terminal payoff Y in {-1,0,1} minus lambda
times own physical NN calls. Lambda has units payoff/call. Small-NN and Rapfi
are different contexts, with different checkpoints, rules, prices and opponents.
The formulas below are for one fixed context. CPU seconds remain separate.
These dimensionless decision models do not set c, hbar or k_B to one; those
physical constants do not enter the declared variables.

## Proposition 94A — joint posterior net-risk preserves the decision target

Fix reached information I, current move c, previous safe move b, and downstream
policy rho. Let theta=(theta_Y,theta_C) be the uncertain conditional means of
the paired differences in terminal payoff and future physical calls. Root costs
already paid cancel in this same-state recommendation comparison. Under a
declared posterior, write mean mu and covariance Sigma. Set v=(1,-lambda)^T.
Then

    M = v^T theta,
    mu_net = mu_Y - lambda mu_C,
    s_net^2 = Sigma_YY + lambda^2 Sigma_CC - 2 lambda Sigma_YC.

This is the exact affine projection of the supplied joint posterior. It requires
no payoff/cost independence. The two marginal variances do not determine it.
For example, with variances (1,100), lambda=0.1 and covariance +10 or -10, the
net variances are respectively 0 and 4 despite identical marginals.

For any kappa>=0, the risk score L=mu_net-kappa*s_net has payoff units.
If the posterior of M is Gaussian and s_net>0, L>0 implies
P(M>0 | data)>Phi(kappa). If only the first two posterior moments exist,
Cantelli gives, for mu_net>0,

    P(M<=0 | data) <= s_net^2/(s_net^2+mu_net^2).

Thus L>0 with kappa>0 implies P(M>0)>kappa^2/(1+kappa^2). At s_net=0,
M=mu_net almost surely, so the sign rule applies directly. These are posterior
statements under the declared model. They do not turn an uncalibrated fitted
posterior into frequentist coverage or assert a realized game improvement.

**Proof.** Linearity of expectation gives the mean; expansion of
E[(v^T(theta-mu))^2] gives the variance. For a Gaussian variable, standardization
gives P(M>0)=Phi(mu_net/s_net). Cantelli applied to M-mu_net yields the displayed
bound. The zero-variance statement follows from E[(M-mu_net)^2]=0.

**Implementation contract.** Use the covariance of the estimated *conditional
means*, not raw predictive outcome variance, for this epistemic risk score.
In a joint linear Gaussian regression with fixed output covariance S and row
mean uncertainty h(x), Sigma_mean(x)=h(x)S. Hence the implementable correction
is sqrt(h(x)*(S00+lambda^2*S11-2*lambda*S01)). Origin93's payoff-only risk term
can be a distinct ablation; it is not this projected posterior. With an estimated
inverse-Wishart covariance, posterior uncertainty may instead be Student-t:
use its covariance/quantile consistently and do not call Phi(kappa) exact.
`posterior_net_lower` implements the common-covariance projection with PSD guards.

**Connection to ZIP BO B2.** For target vector theta, observed vector O with
covariance S_O and cross-covariance C, and compressed observation T O, let

    E_T = C S_O^dagger C^T
          - C T^T(T S_O T^T)^dagger T C^T.

The lost posterior-mean innovation of the net target is **v^T E_T v**, not
trace(E_T), entropy loss, or the payoff coordinate alone. The scalar Gaussian
two-action KG loss is at most sqrt(v^T E_T v/(2*pi)). E_T can be nonzero while
v^T E_T v=0: losing a direction orthogonal to this decision contrast is harmless
for this one-step target. This specialization directly connects FRG compression
to the cost-priced decision. It does not certify all future Bellman queries.

### 94A.1 — Gibbs variational risk on the same net utility

For a finite posterior law P of net contrast M, let beta>0 have units inverse
payoff and define the entropic certainty equivalent

    rho_beta(M) = -(1/beta) log E_P exp(-beta M).

For every Q absolutely continuous with respect to P,

    E_Q M + KL(Q||P)/beta
       = rho_beta(M) + KL(Q||Q*)/beta,
    Q*(m) = P(m) exp(-beta m)/E_P exp(-beta M).

This follows by inserting log(Q/Q*)=log(Q/P)+beta*M+log E_P exp(-beta*M)
and taking Q expectation. Nonnegativity of KL makes Q* the minimizer, proving
the variational formula inf_Q{E_Q M+KL(Q||P)/beta}=rho_beta(M). Exact zeros of
P constrain Q's support; they are not given artificial likelihood mass.
For M Gaussian with mean mu_net and variance s_net^2, its moment generating
function gives **rho_beta=mu_net-beta*s_net^2/2** exactly. The full joint net
variance from94A is therefore the correct quadratic term. For finite support,
rho_beta lies between the essential minimum and the mean, tends to the mean
as beta tends to0, and expands as mu-beta*variance/2+O(beta^2).

This gives a concrete FEP/statistical-physics-inspired ablation on the same
priced utility with a KL penalty. It changes the risk criterion, so beta=0
risk-neutral control remains a separate baseline. A Gaussian working
posterior supports its exact formula only inside that model. Using the
posterior of conditional means expresses epistemic caution; using the
predictive outcome law expresses outcome-risk aversion. Declare which is
used and freeze beta before the applicable calibration/holdout comparisons.
`entropic_certainty_equivalent` implements the finite law with a stable
minimum shift; the Gaussian form directly reuses the net covariance.

**Current regression-family binding.** The real policy83 lineage integrates an
inverse-Wishart output covariance, giving a matrix-normal/inverse-Wishart model
whose marginal conditional-mean posterior is Student-t. A nondegenerate
Student-t has no nonzero exponential moment, so the displayed Gaussian entropic
formula is **not** its exact certainty equivalent (the negative-tail integral
diverges). A deployed Gaussian formula must be labeled a moment-matched
Gaussian working approximation. An explicitly finite bootstrap posterior has
a finite Gibbs score and uses the finite-law function directly. Posterior
variance and Gaussian tail probability must likewise be distinguished from
exact Student-t quantiles.

## Proposition 94B — a common-law robust retention policy

Hold acquisition policy and reached population fixed. Let i index a *declared*
finite context partition, and let each vertex P_l be a complete law of context,
paired payoff and future cost. Define

    A_li = E_l[1_{I=i}(Delta Y-lambda Delta C_future)].

Columns include context probability. They are not merely conditional means.
For retention probabilities p_i in [0,1], solve

    maximize t, subject to t <= sum_i A_li p_i for every l.

This is the exact robust value over conv{P_l}. Its dual is

    min_{alpha in simplex} sum_i [sum_l alpha_l A_li]_+.

The value is nonnegative because p=0 is feasible. If the actual fixed-population
law belongs to the specified convex hull, the optimized policy's expected gain
is at least that value. Empirical/bootstrap vertex generation alone does not
establish that containment; absent a coverage input, this is a working robust
objective suitable for candidate generation and subsequent whole-game testing.

**Proof.** For fixed p, expectation is affine in the law, so the infimum over the
convex hull is attained at one of its vertices. Max-min exchange holds for the
compact policy box and finite law simplex by finite LP duality. Maximizing each
p_i independently against the mixture alpha gives the positive part. These
are exactly the ZIP's common-witness hypotheses specialized to implementation.

**Why the witness matters.** A=[[.15,-.05],[-.05,.15]] has optimum .1 at p=(1,1)
and dual alpha=(.5,.5). Choosing the adverse row separately in each column
constructs a different law set; adding (-.05,-.05) changes the optimum to 0.
The entire bootstrap draw must therefore remain one vertex across every context.
Do not independently bootstrap or minimize each cell and call the result the
same posterior/law region.

**Randomization matters.** For A=[[.5,-.5],[-.05,.1]], randomized p=(1,11/12)
has value1/24, whereas the best binary p has value0. A deterministic native
implementation must solve its binary restriction, or implement the returned
probabilities with a predeclared reproducible, independent random mechanism.
Hard thresholding the LP probabilities does not retain the LP guarantee.
`robust_retention` returns primal/dual values and p; it never silently rounds p.

## Proposition 94C — change-event value and its sampling contract

Before an optional acquisition, fix the available information I and a coupled
reference continuation rho. Let a0 be the current decoded move and a1 the
move after the acquisition, A=1{a1!=a0}. Let d>=0 be the incremental root calls.
Suppose equal decoded actions imply the **same downstream continuation law and
coupling** (same history, rho, seed/reset/cache convention). Define the paired
downstream net contrast L=Delta Y-lambda Delta C_future. Then L=0 on A=0 and

    v_acquire(I) = p(I)m(I) - lambda c(I),
    p=P(A=1|I), m=E[L|I,A=1], c=E[d|I].

If p=0 the product pm is defined as0 without defining m on the null event.
The new root cost is paid on both outcomes and remains in c. In particular,
a 1% chance of improving payoff by1 cannot pay for two new calls at lambda=.01.

**Proof.** Partition the conditional expectation of L-lambda*d by A. The equal
continuation condition removes the A=0 term, and the law of total expectation
gives the product. If tree/cache carry-over changes downstream cost even with
the same move, use pm+(1-p)m0-lambda*c; action equality alone is insufficient.

The full predictive variance under this same joint law is

    Var(A L-lambda d|I)
      = p Var(L|A,I)+p(1-p)m^2+lambda^2 Var(d|I)
        -2 lambda Cov(A L,d|I).

Dropping the last term loses the cost/information coupling. The covariance is
p(E[Ld|A,I]-m E[d|I]); independence is not needed.

For fitted p_hat in [0,1], m_hat and c_hat,

    |v-v_hat| <= |p-p_hat| |m| + p_hat |m-m_hat|
                 + lambda |c-c_hat|.

This follows by adding and subtracting p_hat*m. A wrong buy/stop sign incurs
at most this error in the two-action fixed-continuation decision. Numerical
bounds must be supplied to claim a certificate; empirical residuals remain
empirical diagnostics.

**Training contract.** The all-prefix *natural* exposure stream identifies p.
Changed-only paired continuations identify m, not p. Same-family roots are
dependent; family blocks remain the uncertainty unit. If enrichment selects
changed and unchanged rows with known positive probabilities r1,r0 within the
same I stratum, its observed change probability q obeys

    p = q*r0/[r1*(1-q)+q*r0].

Unknown selection probabilities or missing support cannot be repaired by
treating q as a natural event rate. The complete natural denominator should
be retained even when expensive labels are collected only on changed roots.

## Proposition 94D — retain the law in Bellman state, then evaluate its occupancy

For latent law index l fixed across the experiment with posterior b_l, a
probe's observation likelihood K_l(o|I,a) updates one common witness:

    b'_l = b_l K_l(o|I,a) / sum_k b_k K_k(o|I,a).

The finite information-state Bellman recursion is

    V_j(I,b) = max{g_current(I,b), g_retain(I,b),
                  max_a E[-lambda d+V_{j+1}(I',b')|I,b,a]}.

Enabled labels and decoder validity are preserved, and terminal V is max of
enabled stop values. Joint outcomes (I',d) carry the correlation. For a
risk-neutral unconstrained expectation, marginal transition plus expected d
gives the same mean; for budget/deadline or risk-sensitive control, realized d
and remaining budget stay in state. Native forced-continuation priorities
cannot be silently replaced by the theoretical always-STOP model.

The ZIP's controlled quotient conditions—enabledness, stop payoffs, paid cost,
pushforward transitions—make the reduced Bellman value and lifted policy exact.
For approximate connections, its recurrence E_H=epsilon_H,
E_j=max(epsilon_j,eta_j+E_{j+1}) gives value error E_j and lifted regret2E_j.
Unknown eta is unresolved, never0. Agreement of separate linear observables
is insufficient after max: P=(1/2,0,1/2), Q=(0,1,0), f=(0,1/2,1), g=reverse(f)
have equal individual means but E_P max(f,g)-E_Q max(f,g)=1/2.

Finally, a candidate's whole-game gain is

    J(pi)-J(rho) = sum_h E_{d_h^pi,a~pi} A_h^rho(s,a).

It uses **candidate** occupancy. With normalized occupancy mu and bounded
f=p*m in [l,u], replacing mu_pi by mu_rho costs at most
H*(u-l)*TV(mu_pi,mu_rho). Conditional enriched rows do not supply this TV or
a density ratio. A full-game paired panel directly measures J(pi)-J(rho) and
is the shortest valid bridge for this cycle.

The exact two-step fixture in the checker has reference-occupancy surrogate
+1/5 and actual gain -9/10; the occupancy bound11/10 is sharp. This is a
scope-specific demonstration, not a universal impossibility result and not
an inferred cause of any historical Quartz result.

## Statistical-physics and information-theory interpretation

The common posterior law and priced decision are the retained statistical
mechanism. An entropy-regularized choice is an optional, separate mutation:
max_p sum p_a Q_a + temperature*H(p) has Gibbs probabilities and value
temperature*log sum exp(Q_a/temperature). The temperature has payoff units,
the correction over hard max lies in [0,temperature*log(number of actions)],
and it vanishes as temperature tends to0. This does not identify computational
temperature with thermodynamic temperature or replace the measured cost.

FEP-inspired epistemic features are tested against target-contrast innovation,
since equal total information can give different action value. IIT-inspired
interaction features are ordinary joint predictive/interaction candidates;
the fitted score is not integrated information Phi and does not imply a
consciousness interpretation. One-at-a-time feature ablations preserve a
clear comparison target. Common-mode uncertainty and action-contrast
uncertainty remain distinguishable in the supplied-law projection fixture.

## Executed checks, code and source status

`theory94_kernel.py` implements hurdle value, known-selection correction,
stable Gaussian KG, covariance/contrast projection, exact finite Bellman,
finite law posterior update, connection recurrence, mean-net risk, and finite
common-law LP. `check_theory94.py` executed with exit0, producing
`THEORY94_CHECKS.json`: **33 named checks**, including810 exact hurdle/cost
cases,99 exact known-selection cases,204 Gaussian compression-bound grid
cases,21 KG cases, finite witness/occupancy/covariance fixtures, and LP
primal/dual checks. Counts describe scoped checks, not independent games.
The ZIP's own91 checks are separate and are not counted here.

Wolfram independently simplified the hurdle variance algebra to `True`.
The primal/dual optimizer is SciPy HiGHS, while exact small fixture values
are rational derivations. The authored checker is a construction check;
it is not a second independent model review. No remote source mutation or
game run was performed by this child.

### Primary literature actually read in this child task

1. Sezener–Dayan (2020), *Static and Dynamic Values of Computation in MCTS*,
   PMLR124:31–40, abstract and §3.1. Distinguishes computational uncertainty,
   future computations and future actions. The known-dynamics assumptions do
   not automatically calibrate Quartz's learned payoff law.
   https://proceedings.mlr.press/v124/sezener20a.html
   https://proceedings.mlr.press/v124/sezener20a/sezener20a.pdf
2. Frazier–Powell–Dayanik (2009), *The Knowledge-Gradient Policy for Correlated
   Normal Beliefs*, model §2 and posterior update §2.1. Its conditional
   measurement errors are independent; shared Quartz continuations require
   their own covariance provenance.
   https://people.orie.cornell.edu/pfrazier/pub/CorrelatedKG.pdf
3. Dean–Givan (1997), *Model Minimization in Markov Decision Processes*,
   pp106–108: homogeneous partitions, quotient model, Theorem4 exact-policy
   lift. Applied here to enabled STOP/ACQUIRE labels and physical cost.
   https://cdn.aaai.org/AAAI/1997/AAAI97-017.pdf
4. Kakade, *On the Sample Complexity of Reinforcement Learning*, §5.2,
   Lemma5.2.1 and finite-horizon proof. The finite occupancy identity is
   established literature, specialized to payoff minus calls.
   https://homes.cs.washington.edu/~sham/papers/thesis/sham_thesis.pdf

Exa was used for primary source search/fetch; SciSpace for discovery; Parallel
for primary occupancy/MCTS cross-check. The exact source claims above use the
original pages, not a generated SciSpace summary. Search and reference formulas
do not establish novelty; no new general theorem priority or strong no-go is
claimed.

### R6 numerical repair

The initial independent pseudoinverses were inconsistent for unequal variance
units: S=diag(1,1e-16), C=(0,1e-8), T=(0,1), Var(target)=1 has exact E_T=0,
but the initial implementation dropped the small full-coordinate variance and
restored it after compression. Also S=0,C=1e-5 was incorrectly admitted by an
absolute full-matrix PSD tolerance. Both pre-repair outputs are preserved in
`PROJECTION94_FAILURES.json`.

The repaired projection standardizes the joint covariance by marginal standard
deviations, rejects nonzero covariance on an exactly zero-variance coordinate,
and builds full and compressed projections from one whitened observation
support. Compression rows are normalized before their SVD. E_T is computed as
a residual Gram matrix on that common support. The function now exposes a
relative numerical rank tolerance1e-12, standardized PSD tolerance1e-9 and the
discarded cross-covariance norm; it reports a floating support approximation,
not exact mathematical rank or a certified error enclosure. A cross covariance
inconsistent with the chosen support raises rather than returning a zero-loss
claim. The two concrete failures are new targeted regressions. No broader
historical campaign was rerun for this repair.

The same bounded review found cancellation in the finite entropic score for
beta=1e-20 with P=(1/2,1/2), values(0,2): the initial function returned0
instead of its mean limit1. The initial outputs for beta1e-20 and1e-16 are
preserved in `ENTROPIC94_FAILURES.json`. The repair uses normalized mass and
expm1/log1p when beta times support span is small, retaining the minimum-shift
formula otherwise. A new targeted regression checks the mean limit.

`skill_context_used`: PhysMath Research Loop1.3.0 c43 main instructions,
THEORY_LOOP R4/R5 definitions and relevant R7 check contract,
POLICY_INTEGRATION and SUBAGENT_MODE, actually read in this child. One bounded
construction/verification pass, no recursive reviewer tree. Output is an
executable mathematical packet for the parent to integrate and publish.
