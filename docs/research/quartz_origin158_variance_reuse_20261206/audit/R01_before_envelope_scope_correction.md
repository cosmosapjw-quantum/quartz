# Origin158 R01 — Research contract and a feasible refresh window

Date: 2026-12-06 (Asia/Seoul). Skill purpose: research position and contract.
Status: conditional proposition derived; numerical example checked below; fresh
training and game experiments belong to C01–C10 after R10.

## Original objective and present mathematical object

Parent is the completed Origin157 at
`1675e0d1326eb7316f19efa40052017e042fbf47`. Preserve root decision quality per
complete paid computation, ordinary interior PUCT, exact rule/history/evaluator
identity, and the separate original P2 criterion. Origin157's 54.8212% persistent
transport saving is the observation motivating the present work; its persistent
costvar still cost 1.8618–4.2619 times uniform sampling on the observed lanes.

The current object is a deterministic finite training population with a fixed
legal-softmax feature map. A snapshot can store the mean gradient and the
snapshot probabilities. Later steps calculate selected **current** gradients,
correct with the actual proposal probabilities, and use a frozen-gradient
control variate. Full-network F/M/J teacher experiments are separate consumers;
their changing representation does not inherit the fixed-feature certificate.

## New candidate N158-R01: a cost-and-drift feasible refresh epoch

The new construction is an explicit intersection of a paid-compute break-even
window with a gradient-variance window. This operational composition extends
NEXT158's earlier overhead accounting; neither renewal accounting nor control
variates are claimed as new mathematical ideas.

Assume a finite epoch of `tau >= 1` updates. Let `K >= 0` be snapshot construction
cost, `r >= 0` the per-update cost of the selected-current-gradient method, and
`u > 0` the per-update uniform baseline cost. These are exact constants in the
following conditional cost model. All three include their declared dense update,
dispatch and transport components exactly once. Their units are seconds.

Suppose parameter displacement between refresh and age `k` is at most `k*a`,
where `a >= 0` has parameter units, and a valid variance envelope is

\[
V_k\le \Lambda^2 k^2a^2,\qquad k=0,\ldots,\tau-1,
\]

with `Lambda >= 0` in gradient/parameter units. Require `V_k <= delta^2`, where
`delta >= 0` has gradient units. The constant-model epoch costs are

\[
C_{\rm candidate}=K+\tau r,
\qquad C_{\rm uniform}=\tau u.
\]

For `u>r` and `Lambda*a>0`, a strictly cheaper epoch satisfying the envelope
exists exactly when the integer interval

\[
\boxed{
\tau_{\min}=\left\lfloor\frac K{u-r}\right\rfloor+1
\ \le\ \tau\ \le\
\tau_{\max}=1+\left\lfloor\frac\delta{\Lambda a}\right\rfloor
}
\]

is nonempty. Proof: strict cost improvement is equivalent to
`tau > K/(u-r)`. The greatest age is `tau-1`, so the variance requirement is
equivalent to `Lambda*a*(tau-1) <= delta`; integer rounding gives both endpoints.
This supplies an explicit candidate epoch rather than assuming that amortized
setup is small. If `Lambda*a=0`, the variance cap imposes no age bound. If `u<=r`,
the stated nonnegative-overhead constant-cost model has no strict cost advantage.

An upper bound on candidate cost and a lower bound on baseline cost can instead
be substituted to obtain a **sufficient** cost certificate. A failed sufficient
certificate does not establish that actual measured costs cannot improve.
Measured timer summaries alone are not guaranteed bounds on future runtime.

### Exact example

Take `K=1/5 s`, `r=1/100 s`, `u=1/20 s`, `a=1/50`, `Lambda=7/10`,
`delta=1/5`. Then `tau_min=6`, `tau_max=15`. At `tau=10`, candidate cost is
`3/10 s` versus `1/2 s`; the largest squared envelope is
`(63/500)^2 = 3969/250000 = 0.015876 <= 0.04`.

## Concrete coding contract

Record the actual refresh epochs, snapshot CPU, selected-gradient CPU, dense
update CPU and whole invocation CPU. A native fixed-feature training loop must
skip the full-population scorer on reuse steps. At the refresh point the first
control-variate update can use the already computed snapshot mean directly;
that fusion is analysed independently in R03. Use a displacement trigger and a
maximum age; record both causes. Compare a fixed-update panel and a separate
whole-CPU panel on unchanged initializations, data, masks and random streams.

## Reuse, novelty and drift

Reused evidence: Origin157's exact persistent transport, failed uniform-baseline
cost/learning comparison, and NEXT158's cost shift and stale-variance derivation.
Historical generic control variates already occur in N153-R06's omitted-node
Horvitz–Thompson audit. The present candidate couples a fixed-head snapshot
innovation estimator to a concrete feasible refresh epoch; historical failure
statuses and performance credits are unchanged. Current historical search scope
and exact payload identities are retained by the literature/mutation audit.

This stage changes neither PUCT's interior rule nor the original P2 threshold.
The new performance claim to test is whole training cost at a declared learning
constraint, followed by a separate deployment/root-quality comparison.

## R1 completion and next dependency

The research unit, original objective, new construction, dimensions, input
contracts and falsifiable cost/variance conditions are specified. R02 supplies
the masked softmax geometry used to obtain a sharper Lambda; R03 supplies the
snapshot innovation estimator and its variance. All empirical performance
statuses remain pending the coding loop.
