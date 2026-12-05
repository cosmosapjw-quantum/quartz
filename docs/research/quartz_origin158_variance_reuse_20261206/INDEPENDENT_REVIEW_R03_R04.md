# Independent analytic review of R03 and R04

Date: 2026-12-06 Asia/Seoul. Reviewer: literature158. Scope: independent derivation from the definitions and source propositions; no new training/game run, no reliance on the author's numerical verdict.

Reviewed source identities:

- R03.md: a0c6c08029ed3758dbff61ea6cf458865499cd761965e8320e4f4d7dc67ad436
- R04.md: 89d47eceb3dd157a7f252d79abca597a2532d41ffb8327eeb053dd3b9d0514d2

## R03 — accepted under the conditional sampling premises

For one fresh draw, Z=w_I delta_I/q_I satisfies E[Z|F_t]=sum_i w_i delta_i and E||Z||^2=sum_i w_i^2||delta_i||^2/q_i. Subtracting the squared mean gives the scalar trace covariance; conditional independence of m fresh with-replacement draws eliminates cross terms and divides that variance by m. Adding the exact snapshot population mean yields the current population gradient. Adaptive snapshot timing and stale proposals do not change this calculation when measurable before the draw. Fresh gradients, exact recorded sampling probabilities and positive support are substantive premises, not optional implementation details.

The fixed-feature masked softmax derivative is (nu_i p_i-y_i)h_i^T. With identical target, legal support and feature row at both parameters, subtraction leaves nu_i(p_t-p_s)h_i^T. Snapshot probability storage is sufficient. At theta_t=theta_s the residual is identically zero, so a fused full-mean update follows exactly; its full-pass and dense-update costs remain payable. The reference to SVRG is appropriate, and the historical N153-R06 overlap is correctly preserved.

Formal clarification: the general statement permits w_i=0 and q_i=0; displayed quotients then need sums restricted to supported indices, or zero-weight terms explicitly omitted. The concrete epsilon/n implementation has positive q everywhere and is unaffected. This is a notation refinement, not a substantive counterexample.

Follow-up source check: the author adopted full support on every population row. The only changed R03 lines are that premise and its quotient explanation. Updated R03 SHA-256 is `504d27f4a3e63234c5988f7967f9d02617bba24f18de327181cab9bbcc770d5c`; the clarification is resolved. The earlier source is retained under the theory audit directory.

## R04 — accepted as an equal-cost convex envelope optimum

The objective has coordinate derivatives -b_i^2/q_i^2 and nonnegative second derivatives 2b_i^2/q_i^3. Compact feasibility and convexity justify KKT sufficiency. Stationarity at a free coordinate gives q_i=b_i/sqrt(lambda), while an active coordinate obeys b_i/sqrt(lambda)<=epsilon/n. Normalization yields the claimed water filling. If epsilon<1 and at least one b_i is positive, lambda is positive and its root is unique. Any zero-b coordinate above its floor can transfer mass to a positive-b coordinate, strictly lowering the objective; hence zero coordinates are at their floors. Positive coordinates then have a unique optimum. The epsilon=1 and all-zero cases are separately handled.

The stated examples are exact rational substitutions: b=(2,1,0), epsilon=3/10 gives q=(3/5,3/10,1/10), whereas the uniform mixture gives (17/30,1/3,1/10). The first objective is10 and the second is171/17 (>10). This analytic comparison verifies that the floor optimum and a uniform mixture are different constructions. No numerical optimizer was run by this reviewer.

The conclusion is limited to the residual Lipschitz-envelope objective and equal marginal sampling costs. It is not an exact optimum of actual mean-subtracted variance, heterogeneous runtime, finite optimization loss, or playing strength.

## Adjacent R05 boundary communicated before finalization

For a damped control variate beta<1, g_t-beta*g_s = [nu(p_t-beta*p_s)-(1-beta)y]h^T. The target term cancels only at beta=1. Damping still admits probability/target storage but must not reuse the undamped target-cancellation identity.
