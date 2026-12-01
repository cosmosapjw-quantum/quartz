# Mathematical scope of convergence and bottleneck claims

All game utilities are dimensionless. C counts physical evaluator calls and lambda has utility per call. No thermodynamic constants are set to unity; information-theoretic/statistical-physics analogies are not asserted to be physical-temperature laws.

## 1. Define the quantity before discussing a rate

For a fixed environment/opening distribution D, fixed evaluator e, opponent o, budget rule B and price lambda, define J(pi)=E[Y(pi)-lambda C(pi)]. A comparable progress curve is Delta_t=J(pi_t)-J(pi_ref) with the same (D,e,o,B,lambda,pi_ref). Changes in any of those coordinates require stratification or a separate estimand. A sequence of largest observed effects under different coordinates has no identified second derivative representing algorithmic convergence.

## 2. Free choice and information value

At a parent stopping state h let b be the incumbent and r the admissible rival. Let D=U_r-U_b, where U includes continuation cost after the forced action under the declared continuation policy. The current probe cost is excluded from D and charged once separately. Let F be the current information, m=E[D|F], and X=E[D|F,O].

The parent-relative expected payoff from observation is E[X_+|F]. The best free action already gives m_+. Consequently pure information value is

\[
G(O|F)=E[X_+|F]-m_+.
\]

Purchase requires comparing G with expected incremental cost, with the free b/free r actions remaining available. A positive m can make E[X_+] positive even when G=0. That is the attribution issue observed in the Origin103 winning example.

## 3. Restricted saturation is not global saturation

Let F subset G be nested information sigma-fields, and A a finite action set with integrable utilities. Conditional Jensen and the tower property give

\[
E[\max_{a\in A}E[U_a|G]\mid F]
\ge \max_{a\in A}E[U_a|F].
\]

Taking expectation proves V(G)>=V(F). Enlarging A gives another weak inequality. If optional priced metapolicies Pi_0 subset Pi_1 retain the old policies, sup_{Pi_1}J>=sup_{Pi_0}J because the old optimum is still feasible. This does not say that a specific new probe improves net value.

Counterexample: D is equiprobably ±1. A constant O_1 has zero G. O_2 revealing D gives G=1/2, positive net .4 at cost .1. Exact board states need not be physically hidden; the uncertainty can concern the result of costly computation.

## 4. Single-query stopping need not imply joint-query stopping

Take independent fair bits Z_1,Z_2 and D=+1 for unequal bits, -1 otherwise. Each bit alone leaves E[D|Z_i]=0, so G_i=0. Together D is known, giving G_{12}=1/2. At cost .1 per query the joint value is .3. `mechanism104.py` checks all four states with exact rational arithmetic. This is a logical counterexample, not an empirical Quartz mechanism or a novelty claim.

The result is compatible with Hay et al.'s myopic-policy theorem: profitable one-step computation implies some computation is optimal; the converse does not follow. Their stronger transition-closed stopping criterion is not established by measuring a few visited states. The blinkered decomposition's action-independence assumption is not adopted for Quartz.

## 5. What would justify a local futility certificate?

Since x_+=(|x|+x)/2 and E[X|F]=m,

\[
G=\frac{E[|X|\mid F]-|m|}{2}
\le \frac{\sqrt{m^2+v}-|m|}{2},\quad
v=\operatorname{Var}(X|F).
\]

The inequality is Cauchy–Schwarz. Suppose certified conditions give |m-mhat|<=epsilon, v<=v_upper, and expected incremental cost >=k_lower. Define d_lower=max(|mhat|-epsilon,0). The bound B(d,v)=(sqrt(d²+v)-d)/2 is increasing in v and decreasing in nonnegative d. Thus

\[
G\le B(d_{\rm lower},v_{\rm upper})\le k_{\rm lower}
\]

is sufficient to reject that one information option. A stable numerical form is v/[2(sqrt(d²+v)+d)] when the denominator is positive; define B(0,0)=0. Gaussianity is unnecessary. Coverage over a finite set of information actions requires valid bounds for every action, and joint/sequential options require their own bounds.

Origin103 provides fitted moments, not the certified true-environment quantities above. Its .02 charge is an upper bound on two calls, not an actual-cost lower bound when terminal/cache shortcuts exist. Therefore the working-model screen is useful but cannot establish environment-level global convergence. `verify104.py` adds 270 finite moment checks and 810 checks with certified mean/variance slack; these verify arithmetic cases, not environment coverage.

## 6. Scalar information and amplitude are not decision value

If D is always positive, information can reduce entropy while leaving the optimal free action unchanged, so G can be zero. Conversely O=epsilon D with epsilon nonzero reveals D exactly in the noiseless finite example, however small Var(O) becomes. An invertible observation rescaling preserves conditional information. A covariance prior must transform by congruence with that rescaling to preserve the fitted inference; fixing it numerically in the new units changes the model.

Accordingly FEP-inspired precision and IIT-inspired integration are tested as calibration and conditional channel-value ablations. The object measured is uncertainty about a decision and the value of coupled observations. It is not a biological Phi measurement. A mutual-information bonus is not added to EVSI without a separate objective justification.

## 7. Operational classification for the next finite experiment set

For each preregistered intervention j in a finite set J, measure paired net gain g_j against the same best-free comparator. Use simultaneous uncertainty bounds [L_j,U_j] under the frozen family sampling model and preserve the representative/diagnostic distinction. For a prespecified practical threshold delta:

- Some L_j>delta with a controlled change in one axis supports that axis as a removable bottleneck within the tested population.
- All U_j<=delta supports local operational convergence for the declared J, target distribution and budget, not all possible metacontrollers.
- Otherwise the discrimination remains unresolved; more independent informative families may be required.

These are inference conditions, not outcomes already achieved. No population likelihood or probability of global convergence is assigned from the current audit.
