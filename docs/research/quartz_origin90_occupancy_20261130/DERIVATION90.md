# Origin90 R2–R7: occupancy-consistent rescue value and Bayesian computation allocation

Status: **derived** propositions below; **numerically checked** exact finite fixtures; engine performance remains for the parent experiment. No general noninferiority or novelty claim is made.

Skill context used: PhysMath Research Loop 1.3.0 `THEORY_LOOP.md`, `POLICY_INTEGRATION.md`, Mathbox `computation-audit`, Exa `Search/references/searching.md`, Parallel `parallel-web-search`. Scope was R2–R7 only, no remote mutation or publishing.

## 1. Scientific contract and authoritative implementation mapping

Let \(\pi\) be frozen native/Python E13 GEOM and \(\rho\) a fixed rescue policy (for the exact decomposition, frozen FULL_G). The opponent is the same frozen NN B32, same seed and color. Reward \(Y\in\{-1,0,1\}\) is always from the designated Quartz player's perspective. Reported score is \((Y+1)/2\); a one-unit change of signed payoff corresponds to 50 percentage points of score on that one game.

Use \(\lambda=0.01\) payoff units per **physical own NN call**, as in `early87.py: PRICE=.01`. Define
\[
J(\pi)=\mathbb E[Y-\lambda N_\pi].
\]
`selector89.py: raw` combines future own-NN difference and extra root calls. The label must retain both terms, with signed future difference. Only extra current-root calls are necessarily nonnegative.

State \(X_t\) includes board history, actor/seat, evaluator/checkpoint, seed and relevant RNG state, current search tree/cache, stage, rescue flag, and opponent algorithmic state. If trees/caches reset per root and all behavior is a deterministic history function, the full history and fixed configuration are sufficient. Dropping retained cache state without such a reset/equivalence changes the MDP.

A macro action is the complete current-turn computation protocol followed by its chosen real move and the fixed opponent reply. The incremental cost is actual own calls in that macro action. This avoids confusing a meta-computation step with a board turn. Finite board horizon and bounded allowed computation ensure a finite augmented horizon; terminal states are padded with zero costs. A common prefix may be included in both paired branches or subtracted from both.

## 2. Two exact performance-difference identities

Let \(r_t=-\lambda c_t\), terminal \(V_H^\sigma(x)=Y(x)\), and
\[
Q_t^\sigma(x,a)=\mathbb E[r_t+V_{t+1}^\sigma(X_{t+1})\mid x,a],
\quad V_t^\sigma(x)=\mathbb E_{a\sim\sigma_t}Q_t^\sigma(x,a).
\]
For the same initial distribution and fixed transition kernel,
\[
J(\rho)-J(\pi)
=\sum_{t=0}^{H-1}\mathbb E_{X_t\sim d_t^\rho}
\left[\mathbb E_{a\sim\rho_t}Q_t^\pi(X_t,a)-V_t^\pi(X_t)\right]. \tag{P1}
\]
To prove it, expand each term as
\(\mathbb E_\rho[r_t+V_{t+1}^\pi-V_t^\pi]\).
Finite summation telescopes to
\(\mathbb E_\rho[\sum r_t+Y]-\mathbb E[V_0^\pi]\).
No independence assumption on tree visits enters.

A second, equally useful identity is
\[
J(\rho)-J(\pi)
=\sum_t\mathbb E_{X_t\sim d_t^\pi}
\left[V_t^\rho(X_t)-\mathbb E_{a\sim\pi_t}Q_t^\rho(X_t,a)\right]. \tag{P2}
\]
Its proof is the same telescope under the baseline trajectory, with the opposite order.

For deterministic GEOM stop action \(s\), rescue macro action \(r\), and rescue probability \(q_t(x)\), the integrands are
\(q_t(x)[Q_t^\pi(x,r)-Q_t^\pi(x,s)]\) in P1 and
\(q_t(x)[Q_t^\rho(x,r)-Q_t^\rho(x,s)]\) in P2.

**Computational consequence:** to explain frozen FULL_G using actual GEOM-occupied roots, branch the first current-turn choice and then run **FULL_G continuation on both branches** (P2). To train a one-rescue advantage relative to GEOM, use GEOM continuation on both branches (P1's advantage), but recognize that exact whole-policy aggregation would then require the new policy's occupancy. Independent new-policy arena evaluation resolves the latter empirical obligation.

## 3. Exact integer telescope for the planned real-engine audit

Under deterministic fixed opening/seat/seed, equivalent root resets, and deterministic B32, let \(h_0,\ldots,h_T\) be the **complete GEOM own-turn trajectory**, including terminal state. Define
\[
W_\rho(h)=100Y_\rho(h)-N_\rho(h).
\]
Here \(N_\rho(h)\) is all remaining physical own calls. If \(n_\pi(h_t)\) is GEOM's current macro cost,
\[
D_t=W_\rho(h_t)-[-n_\pi(h_t)+W_\rho(h_{t+1})].
\]
Then, using \(W_\rho(h_T)=100Y_\pi\),
\[
\boxed{\sum_tD_t=
100(Y_\rho-Y_\pi)-(N_\rho-N_\pi).} \tag{P3}
\]
The right-hand side comes from separate complete games. The left-hand side uses the actual \(\rho\) current-root choice/cost versus GEOM's current-root choice/cost, followed on both branches by \(\rho\).

This can be checked in integers, without floating tolerance. Same move with extra search still contributes negative cost and must be retained. A proof-bypass root contributes zero only if the policies have the same action, same own-call cost, and same next augmented state. Subsampled roots do not support the exact gamewise equality. For stochastic opponents or evaluator randomness, P2 remains an expectation identity; a single sampled gamewise equality needs matched conditional expectations rather than arbitrary common random numbers.

## 4. Two distinct mechanisms behind discrepant root and arena labels

For any continuation \(\kappa\), define
\(b_t=Q_t^\kappa(r)-Q_t^\kappa(s)\) and
\(a_t=Q_t^\pi(r)-Q_t^\pi(s)\).
If current macro reward/cost contracts coincide,
\[
a_t-b_t=(P_r-P_s)(V_{t+1}^\pi-V_{t+1}^\kappa).
\]
Consequently,
\[
|a_t-b_t|\le
\operatorname{span}(V_{t+1}^\pi-V_{t+1}^\kappa)
\,\operatorname{TV}(P_r,P_s). \tag{P4}
\]
This is sharper than the immediate \(2\|\cdot\|_\infty\) bound and shows exactly which continuation discrepancy matters.

If labels are averaged under a screen distribution \(\nu_t\), the mismatch also contains
\[
J(\rho)-J(\pi)-\sum_t\mathbb E_{\nu_t}[q_tb_t]
=\sum_t(\mathbb E_{d_t^\rho}-\mathbb E_{\nu_t})[q_tb_t]
+\sum_t\mathbb E_{d_t^\rho}[q_t(a_t-b_t)]. \tag{P5}
\]
The first term is occupancy; the second is continuation. Importance ratios require absolute continuity. A deterministic baseline that never reaches a target state cannot supply a finite density ratio there.

Exact finite example: stop reaches L, rescue reaches R and costs one call. GEOM continuation values are \(V^\pi(L)=0,V^\pi(R)=1\); C0 continuation gives zero at both states. The same root's priced label is \(99/100\) under GEOM and \(-1/100\) under C0. Thus no C0 payoff gain and a real policy gain are mathematically compatible. Separately, statewise advantages \((1,-1)\) average to \(4/5\) under occupancy \((.9,.1)\) and \(-4/5\) under screen weights \((.1,.9)\).

These constructions demonstrate mechanisms. The actual Origin89 four extra FULL_G arena outcomes require the new rootwise engine audit for attribution.

## 5. Bayesian net-value posterior and a defensible selective gate

For a feature cell, retain joint outcome support
\[
z_j=\Delta Y_j-\lambda\Delta N_{\mathrm{total},j}.
\]
Costs and payoffs belong to the same paired continuation. Modeling only payoff classes while treating fitted conditional costs as known omits cost uncertainty; a joint outcome support avoids this particular omission.

Let \(\theta\mid\mathcal D\sim\mathrm{Dirichlet}(\alpha)\),
\(A=\sum\alpha_j\), \(p_j=\alpha_j/A\), and true cell mean
\(M=\sum\theta_jz_j\). Dirichlet second moments give
\[
m=\mathbb E M=\sum p_jz_j,\qquad
v=\operatorname{Var}M=
\frac{\sum p_jz_j^2-m^2}{A+1}. \tag{P6}
\]
The numerator is predictive outcome variance; \(v\) is uncertainty in the mean. They are different quantities.

A mean gate acts for \(m>0\). For posterior adverse-mean tolerance \(\delta\in(0,1)\), Cantelli gives
\[
m> \sqrt{(1-\delta)v/\delta}
\ \Longrightarrow\
\Pr(M\le0\mid\mathcal D)<\delta. \tag{P7}
\]
For \(v=0\), positive \(m\) suffices. This is model-conditional, cellwise evidence, not a frequentist arena noninferiority certificate. Fractional family weights create a power/generalized posterior; within-family visits are not independent samples. Empirical prior fitting must exclude CAL/TEST/ARENA outcomes. A finite prior support must describe observed or explicitly predeclared plausible outcomes; it does not discover an unrepresented harmful tail.

No forced activation is needed: a gate that does not trigger on held-out data is a valid empirical result, while its code remains executable.

## 6. FEP-inspired epistemic term as an observable acquisition rule

A principled epistemic test can target **which new independent training family to label**, rather than add raw entropy to live utility.

After one modeled independent outcome \(j\), the posterior mean becomes
\(m_j=(Am+z_j)/(A+1)\), with predictive probability \(p_j\). The decision is stop (utility 0) or rescue (mean \(m\)). Therefore
\[
\operatorname{EVSI}
=\sum_jp_j\max(0,m_j)-\max(0,m)\ge0. \tag{P8}
\]
The equality \(\sum p_jm_j=m\) and convexity of \(\max(0,\cdot)\) prove the inequality for this hypothetical single categorical observation. Actual opening-family observations comprise correlated fractional root outcomes, so the code uses the formula only as a family-ranking surrogate, not exact joint family EVSI. The executed retrospective acquisition comparison is FIRST versus ENTROPY versus EVSI under the same cap on measured recorded collection calls; retained family mass may differ. No new calls are represented as being saved by that replay.

For update mass \(w\), use \(m_j=(Am+wz_j)/(A+w)\). With fractional \(w\), the same algebra yields a generalized-posterior acquisition score. This is **not** the value of one live MCTS simulation unless that simulation is demonstrated to update this outcome model through exactly that predictive kernel. The FEP connection is a bounded hypothesis about useful epistemic selection, with P8 as the explicit mechanism.

## 7. Statistical-physics and information-geometry proposition

For a positive outcome distribution \(p\), net utility support \(z\), and dimensionless KL radius \(\varepsilon\),
\[
g_\varepsilon=\min_{q:D_{\rm KL}(q\|p)\le\varepsilon}\sum_jq_jz_j
=\sup_{\tau>0}\left[-\tau\log\sum_jp_je^{-z_j/\tau}-\tau\varepsilon\right]. \tag{P9}
\]
The Lagrangian first-order condition and normalization give the Gibbs tilt
\(q_j\propto p_je^{-z_j/\tau}\). Strict positivity and the feasible interior for \(\varepsilon>0\) justify finite-dimensional convex duality; boundary concentration at minimum-utility support is treated as a limit. The partition expression supplies a concrete free-energy functional. \(\tau\) has utility units, not a measured physical temperature. If writing \(\tau=k_BT_{\rm eff}\), retain \(k_B\) and explicitly call \(T_{\rm eff}\) an auxiliary scale.

For nonconstant bounded support and small positive radius,
\[
g_\varepsilon=m-\sqrt{2\varepsilon\sigma_{\rm pred}^2}+O(\varepsilon). \tag{P10}
\]
Expand log partition in inverse temperature:
\(\log E_pe^{-\beta z}=-\beta m+\frac12\beta^2\sigma^2+O(\beta^3)\);
the optimizer has \(\beta=\sqrt{2\varepsilon/\sigma^2}+O(\varepsilon)\).
This supplies a Fisher-local correction with a known domain. \(\varepsilon=1/A\) would be a sensitivity choice, not a calibrated posterior confidence level.

A separate binary action regularization,
\[
\max_{q\in[0,1]}qm-\tau D_{\rm KL}(\mathrm{Bern}(q)\|\mathrm{Bern}(p_0)),
\]
has \(q^*=\mathrm{logistic}(\mathrm{logit}(p_0)+m/\tau)\) for \(0<p_0<1,\tau>0\), by strict concavity. A deterministic prior \(p_0=0\) cannot open rescue under finite forward KL. Do not silently epsilon-smooth it and call that policy parity. P9 applied to positive Dirichlet outcome probabilities avoids this action-support issue and can be tested as a deterministic robust-mean gate.

## 8. Executable evidence and implementation artifacts

`theory90_checks.py` run with Python 3.12.14, exit 0:
- 256 exhaustive deterministic-policy pairs on one rational two-state/two-step stochastic MDP;
- 96 seeded rational MDP/policy fixtures, horizons 1–4, states 2–4;
- both P1 and P2 exact on all 352 fixtures using fractions.Fraction;
- 100 exact Dirichlet moment checks and 100 EVSI convexity checks;
- exact counterexample gains \(99/100,-1/100\).

`theory90_primitives.py` contains posterior moments, Cantelli lower bound, EVSI acquisition priority, stable Gibbs binary update, and KL worst-mean solve. It ran exit 0. For \(p=(.5,.5),z=(-1,1),\varepsilon=.1\), Gibbs solve gives \(-0.4395892523228194\); independent enumeration of 99,999 binary probabilities gives \(-0.4395800000000001\), within the predeclared \(2.1\times10^{-5}\) grid resolution bound.

Wolfram Language returned stationary derivative 0, negative curvature \(\tau/[q(q-1)]\), Bernoulli Fisher metric \(1/[p(1-p)]\), log-partition derivatives \(-E z\) and \(\operatorname{Var}z\), and exact toy gains. Code/output are in `theory90_wolfram.json`. CAS is an independent calculation mechanism, not an independent scientific reviewer.

All standalone files are local drafts for parent integration; no engine state or remote repository was edited. Parent must bind any integrated tests to final file hashes.

## 9. Primary literature and transport scope

1. Hay, Russell, Tolpin & Shimony (2012), *Selecting Computations: Theory and Applications*, UAI. [Primary PDF](https://arxiv.org/pdf/1207.5879); [proceedings record](https://proceedings.mlr.press/r10/hay12a.html). Definition 3 constructs the metalevel MDP; Theorem 4 gives terminal utility minus computation cost; Definition 6 and Theorem 7 relate a myopic computation policy to the optimum. We reuse the net-value objective and state construction. Its Bernoulli sample bounds require its explicit sampling model and are not imported into deterministic NN PUCT.

2. Sezener & Dayan (2020), *Static and Dynamic Values of Computation in MCTS*, UAI, pp. 31–40. [Primary PDF](https://proceedings.mlr.press/v124/sezener20a/sezener20a.pdf); [record](https://proceedings.mlr.press/v124/sezener20a.html). Definitions 1–4 and Proposition 2 distinguish knowledge states, static/dynamic values, VOC and Bayesian simple regret. This supports treating computation value as a consequence of future decisions, while their particular optimality assumptions are not assumed for Quartz. SciSpace independently located the paper; primary PDF inspected.

3. Schulman et al. (2015), *Trust Region Policy Optimization*, ICML. [Primary PDF](https://proceedings.mlr.press/v37/schulman15.pdf). Equation (2) uses the updated-policy visitation distribution in the performance difference. The fetched proceedings text is cost-minimization notation, so reward-maximization uses the sign-converted form. Its discounted global KL bound is not substituted for the finite-horizon P1/P2 derivations here. Fisher/KL local approximations provide literature context; P9–P10 are derived explicitly above.

Search provenance: Exa, Parallel and SciSpace all executed. Primary PDFs rather than discovery snippets supply the cited mathematical scope. The most useful new experiment is the exact P3 engine telescope, because it directly distinguishes continuation and occupancy effects with the existing frozen models.
