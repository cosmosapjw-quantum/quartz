# Origin158 R03 — Conditional snapshot innovation and fused refresh

Date: 2026-12-06 (Asia/Seoul). Skill purpose: claims and hypotheses.
Candidate: **N158-R03, target-cancelled fixed-head snapshot control variate**.
Status: derived under the stated conditional-sampling contract.

## Precisely typed stochastic object

The population has finite size `n`, fixed weights `w_i>=0` summing to one, and
finite gradients `g_i(theta)`. Before step `t`, the sigma-field `F_t` contains
the current parameter, a snapshot parameter `theta_s`, all snapshot gradients
and their exact weighted mean `mu_s`, data/mask/feature identities, the proposal
`q_t`, and every past draw. The snapshot time may have been chosen adaptively
from the past. Require `q_t,i>0` wherever `w_i>0`. Draw `m>=1` indices freshly,
independently with replacement conditional on `F_t`. Their actual conditional
probabilities are `q_t`.

Set `delta_i,t=g_i(theta_t)-g_i(theta_s)`,
`delta_mu_t=sum_i w_i delta_i,t`, and

\[
\widehat g_t^{\rm CV}
=\mu_s+\frac1m\sum_{b=1}^m
\frac{w_{I_b}}{q_{t,I_b}}\delta_{I_b,t}.
\]

Then

\[
\boxed{\mathbb E[\widehat g_t^{\rm CV}\mid\mathcal F_t]
=\mu(\theta_t),}
\]

\[
\boxed{
\mathbb E[\|\widehat g_t^{\rm CV}-\mu(\theta_t)\|^2
\mid\mathcal F_t]
=\frac1m\left[
\sum_i\frac{w_i^2\|\delta_{i,t}\|^2}{q_{t,i}}
-\|\delta\mu_t\|^2\right].}
\]

Proof: one draw has conditional mean `sum_i w_i delta_i,t` by cancelling the
actual `q_t,i`; adding `mu_s` gives the current full mean. Expanding the centered
second moment gives the bracket. Conditional independence makes the minibatch
cross terms zero and divides variance by `m`. No independence between the
current parameter and its past is required. The formula does require the exact
snapshot population mean; replacing it by an arbitrary stochastic estimate
adds its conditional error and changes this statement.

## Fixed-head cache representation and target cancellation

Use R02's head, fixed target `y_i`, actual mass `nu_i`, feature `h_i` and legal
support. The residual is

\[
\delta_{i,t}
=\nu_i[p_i(\Theta_t)-p_i(\Theta_s)]h_i^T.
\]

Thus the cache needs snapshot probabilities, features, target masses and the
snapshot mean; it does not need all `n` dense `A*d` per-example gradient matrices.
The target cancels exactly in the residual. The mean still includes the target
and must be recomputed if target or any relevant identity changes. R02 gives

\[
V_t^{\rm CV}(q_t)\le U_{q_t}(\Theta_t-\Theta_s)
\le D_{s,t}^2\sum_i\frac{w_i^2L_i^2}{q_{t,i}}.
\]

For uniform objective weights and `q_i>=epsilon/n`, this becomes
`V_t^CV<=D^2 (mean_i L_i^2)/epsilon`. Unlike the old raw-gradient stale proposal,
this variance starts at zero at a true refresh.

## Fused first update

At a refresh, `theta_t=theta_s`, so every residual is zero. The estimator equals
`mu_s` for every possible draw. Therefore the first CV update can use the full
mean already computed by the refresh and execute zero additional selected-row
gradient evaluations. This saves precisely those extra evaluations; it does not
remove the paid snapshot mean calculation or the dense parameter update.
For paired experiments, use random variates indexed by global step so skipping
these evaluations does not silently shift the later common-random-number tape.

## Numerical and implementation boundary

The frozen proposal is allowed to be stale. Each selected gradient is evaluated
at the current parameter and divided by the probability actually used for that
draw. The snapshot mean/probabilities must belong to the same recorded snapshot.
If floating computation returns `g_hat_computed=g_hat_exact+e_t`, the conditional
mean changes by `E[e_t|F_t]`; record or bound this residual. A finite tolerance
check is a numerical result, not an outward-rounding certificate.

The selected-current-gradient loop must skip the full scorer on reuse steps.
Cache identity checks are feature, target, mass, mask and snapshot identities.
Use `epsilon>0` for a finite full-support guarantee. A target change or hidden
update requires refresh/reinitialization, even if its board features have the
same length. These constraints are included in the Rust consumer contract.

## Scope of reuse and novelty

The control-variate principle is established. Quartz N153-R06 already used a
residual-corrected omitted-node HT audit. The new composition is the masked
fixed-head snapshot-probability cache, target-cancelled current innovation,
full-loop native training and fused paid refresh. Its closest algorithmic
ancestor is SVRG (Johnson–Zhang 2013); literature mapping is maintained separately.
Direct157 parents: N157-C02, N157-C08. Historical N153-R06 is a component source,
with no transferred empirical credit. Playing strength remains a separate test.
