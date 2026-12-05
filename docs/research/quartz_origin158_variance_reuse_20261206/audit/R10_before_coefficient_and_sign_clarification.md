# Origin158 R10 — Closing the stochastic teacher-to-student bridge

Date: 2026-12-06 (Asia/Seoul). Skill purpose: closure and resumable coding handoff.
Candidate: **N158-R10, separated stochastic/teacher/rounding drift recurrence**.
Status: conditional RMS parameter-error bound derived; it supplies an auditable
consumer contract, not a completed performance experiment.

## What has been derived and what the code must consume

R01 supplies a cost-and-envelope epoch window; R02 supplies masked quotient
geometry; R03 supplies an unbiased selected-current-gradient innovation and
fused refresh; R04 supplies a full-support envelope allocation; R05 supplies
covariance-safe damping; R06 supplies a shared calibration coefficient for full
networks at their initial parameters; R07 supplies a predictable stopped
descent ledger; R08 supplies a direct-policy reference-value bound; R09 supplies
typed historical prior transfer with a bounded scheduling perturbation.

The new closing lemma combines the fixed-head teacher discrepancy, stochastic
innovation variance and numerical disturbance without silently treating their
errors as independent. It is the formal boundary for interpreting C-stage
traces, especially a near-zero innovation at refresh.

## RMS trajectory statement

Compare a reference deterministic full-gradient fixed-head sequence `phi_t`
with an adapted stochastic sequence `theta_t`, starting with known
`R_0=sqrt(E||theta_0-phi_0||^2)`. Both use the same features, masks, batch order,
step sizes and reference loss curvature contract. Suppose the reference update
map `T_t` is `rho_t`-Lipschitz, and at the current stochastic parameter the
alternative teacher introduces a predictable gradient difference `b_t` satisfying
`||b_t||<=B_t`. The stochastic gradient noise `xi_t` satisfies
`E[xi_t|F_t]=0` and `E||xi_t||^2<=U_t/m`, where `U_t` is a deterministic upper
bound after taking expectation (or a valid unconditional bound on the conditional
variance envelope). Let the actual numerical update disturbance `e_t` satisfy
`sqrt(E||e_t||^2)<=eps_t`. It may depend on the current sample.

The update difference can be written

\[
\theta_{t+1}-\phi_{t+1}
=T_t(\theta_t)-T_t(\phi_t)-\eta_t b_t-\eta_t\xi_t+e_t.
\]

Before adding `e_t`, conditional zero mean removes the cross term with the
predictable first three terms. The triangle inequality and Cauchy–Schwarz give

\[
\mathbb E\|T_t(\theta_t)-T_t(\phi_t)-\eta_t b_t\|^2
\le(\rho_tR_t+\eta_t B_t)^2.
\]

Minkowski's inequality in `L^2` then gives

\[
\boxed{R_{t+1}\le
\sqrt{(\rho_tR_t+\eta_tB_t)^2+\eta_t^2U_t/m}+\varepsilon_t.}
\]

No zero-mean or independence assumption is made for floating error. It is added
outside the square root. Treating its covariance with the sampled gradient as
zero would need an additional proof. If `U=0` and `eps=0`, the recurrence reduces
to the existing deterministic teacher forcing bound. With identical teachers
`B=0`, it separates stochastic variance from numerical drift. All terms have
parameter units after multiplication by eta.

For matched teacher masses the fixed-head teacher term is
`b_t=(P_alt-P_ref)^T H_t/B_batch` up to the sign convention chosen in the update.
If actual stored row masses differ, include the corresponding policy-probability
term or its explicit norm bound; target renormalization cannot be silently
introduced to remove it. With a common ridge lambda, the reference update has
`rho_t=max(|1-eta_t lambda|,|1-eta_t(L_t+lambda)|)` by the Hessian spectral bound.

The RMS statement is over repeated fresh algorithmic draws. A single recorded
trajectory is checked with a pathwise residual recurrence or reported as one
sample; it does not establish this expectation bound empirically by itself.

## Coding handoff and stop conditions

Freeze the corrected native binary, normalization protocol, fresh panel,
source hashes, seeds, candidate identities, fixed-update and CPU-limited timers
before observing outcomes. Implement the complete fixed-feature training loop
in Rust so reuse steps evaluate only selected current rows. Track snapshot
means/probabilities, actual q, ages, displacement and refresh causes; execute the
fused first update without extra sampled gradients. Measure whole invocation
cost including refresh and dense updates. Keep uniform, fresh-scoring and raw
stale proposal controls as separately identified arms.

For J, select the shared coefficient from calibration-only initial gradients
and guard the actual stored targets as R06 states; train/test final losses must
not choose it. Use all23 native lanes and all currently verified compatible
external routes, with their measured resource/rule classes retained. Common-model
M-search/F-search and J/F student common-F deployment are different contrasts.

Stop a performance promotion if actual current-gradient correction is wrong,
cache identity fails, a finite numerical check exceeds its declared allowance,
whole cost fails the declared learning-constrained comparison, or the separate
strength criterion is unresolved. Preserve useful components and negative
results with typed evidence. No new strong no-go theorem is claimed here.

The theory stage is complete when these derivations, their finite discriminating
checks and the focused independent reviews are attached. Actual implementation,
training, games, harness updates and backups remain the following C01–C10 unit.
Every stage keeps the original root-computation objective and unpromoted P2.

Direct157 parents: N157-R03 and N157-R10. The new component is the explicit
RMS composition of teacher error, conditionally centered innovation and
possibly sample-correlated numerical disturbance, with a consumer-level
identity/units ledger.
