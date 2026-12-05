# Origin158 focused mathematical audit

Date: 2026-12-06, Asia/Seoul. Method: Mathbox proof-audit, applied to the current
snapshot/control-variate, refresh, teacher-mixture and error-composition claims.
This is the theory author's **self-audit**. The separately identified
`../literature/INDEPENDENT_REVIEW_R03_R04.md` and
`../literature/INDEPENDENT_REVIEW_R06_R10.md` are independent analytic reviews.
The accompanying manifest binds each reviewed file to its SHA-256. No proof
assistant kernel was run, and finite floating tests are not universal proofs.

## Verdict and claim boundary

The exact-real propositions below are derived under their explicit hypotheses.
Finite discriminating controls passed at their recorded tolerances. Four core
propositions also received independent algebraic review. No present result
establishes faster whole training, better later full-network loss, stronger
MCTS decisions, or the original P2 criterion. Those are the following coding
loop's separately identified empirical questions.

| Claim | Author audit verdict | Independent review | Computational boundary |
|---|---|---|---|
| R01 integer cost/envelope epoch window | Valid for the declared constant-cost and envelope-acceptance policy | Parent review corrected an earlier overstatement | Timer summaries are observations; they are not future runtime bounds |
| R03 conditional snapshot estimator and fused refresh | Valid with exact snapshot mean and positive actual proposal probabilities | Accepted; full-support notation amendment closed | Current selected gradients, frozen identities and the actual sampling law are required |
| R04 floor-constrained envelope optimizer | Valid equal-marginal-cost convex optimum | Accepted | Real-valued optimum; a finite-grid implementation is a separately quantified realization |
| R05 covariance-safe damping | Valid against the raw estimator under the same proposal | Adjacent algebraic boundary independently checked | A valid pre-draw upper bound on innovation variance is required |
| R06 common teacher coefficient | Valid for initial calibration-gradient discrepancy | Accepted; cost-count amendment closed | Full-network initial gradient only; actual stored-target guard is finite numerical control |
| R10 RMS error composition | Valid with deterministic bound coefficients and conditional centering | Accepted; ridge typing amendment closed | Expected RMS over draws; no confidence assertion from one trajectory |

## Dependency graph and proof obligations

The logical chain is
`fixed masked head -> R02 Lipschitz geometry -> R03 innovation variance ->
R01 refresh window / R04 allocation / R05 damping -> R07 stopped-descent
ledger / R10 error composition`.
R06 follows an independent target-affinity argument for full-network gradients
at a fixed parameter. It does not borrow R02's fixed-feature trajectory bound.
R08 concerns a direct policy's expected value against a fixed reference vector.
R09 concerns the finite scheduler distribution and has no performance theorem.

| Obligation | Decisive reasoning or evidence | Disposition |
|---|---|---|
| Conditional estimator law | For a fresh draw, cancel its actual `q_i` in `E[w_I delta_I/q_I]`; conditional independence removes minibatch cross terms | Discharged analytically; enumerated small-population controls agree |
| Adaptive refresh timing | Current parameter, snapshot, proposal and identities are all measurable before the current draw | Explicit premise; code must preserve it |
| Target cancellation | `(nu*p_t-y)h^T-(nu*p_s-y)h^T = nu*(p_t-p_s)h^T` with identical target, feature and mask | Discharged; changing any of these invalidates the stored control |
| Nonunit target mass | `d CE/dz = nu*p-y`, with actual `nu=sum(y)` | Included in R02/R03/R06/R10 and finite controls |
| Fused refresh | At exactly equal current and snapshot parameters every residual vanishes, leaving the already paid population mean | Discharged; dense update and snapshot pass remain payable |
| Cost/variance intersection | Strict cost inequality gives the lower integer endpoint; the selected envelope policy gives the upper endpoint | Valid policy equivalence; not a necessity theorem for actual variance |
| Exploration floor | Positive `epsilon/n` makes every quotient defined; R04's KKT conditions supply the real optimum | Discharged; exact finite-grid law handled by C01 |
| Damping correlation | `Cov(G_t,G_s) >= V_s-sqrt(V_s*U)` follows from Cauchy–Schwarz | Discharged for valid `U`; a numerically underestimated envelope loses the guarantee |
| Damped target term | For `beta<1`, retain `-(1-beta)*y`; only undamped innovation cancels the target completely | Correction incorporated before publication |
| Full-network target affinity | Common network Jacobian multiplies the target-affine policy/value derivatives | Discharged at each common initial parameter; later changing features are outside the claim |
| Seedwise shared coefficient | Intersect exact one-dimensional quadratic feasible intervals and project the pooled minimizer onto the intersection | Discharged; no independence assumption among the three seeds is needed |
| Floating J target | Recompute every seed's actual stored-target gradient; predeclare up to nine joint coefficient attempts and exact F fallback | Finite safeguard; up to 27 seedwise J-gradient evaluations, all charged |
| Numerical disturbance in RMS | Conditional centering cancels the predictable cross term, then the `L2` triangle inequality adds correlated rounding outside the square root | Discharged; coefficients outside expectation are deterministic bounds |
| Novelty scope | Generic control variates already occur in N153-R06; specific new consumers and direct157 parents are named | Operational composition novelty in the inspected record only |

## Corrections retained as evidence

R01 originally treated an upper-envelope condition as necessary for actual
variance feasibility. The corrected statement is exact for the declared
envelope-checking policy only. The original draft is retained under `audit/`,
and `check_R01.py` contains an actual-zero-variance counterexample to the stronger
reading.

R03 now requires positive proposal probability on every row, including rows of
zero objective weight, so no `0/0` term is left undefined. Its earlier draft is
retained under `audit/`. The compact candidate formula was clarified to include
the minibatch factor `1/m`; the stage proof already contained it.

R05 explicitly retains the target term for damping below one. R06 now counts
nine joint coefficient attempts as up to 27 seedwise gradient evaluations, and
the independent review records before/after identities. R10 explicitly requires
deterministic nonnegative recurrence coefficients, fixes the teacher-difference
sign convention and states `lambda>=0`; the earlier substantive draft is
retained under `audit/` and the narrow final amendment is source-bound in the
independent review.

## Numerical controls and what they do not prove

Three scripts produced ten result files: exact-rational epoch and stopping
controls; masked gradients and quotient bounds; fully enumerated conditional
means/covariances; convex allocation controls; damping; synthetic explicit
full-network backpropagation; sharp two-action softmax bounds; finite KL tilts;
and a complete six-step binary-path RMS enumeration with sample-correlated
rounding. The manifest records source hashes, outputs, arithmetic, seeds and
commands. Parent independently reran all three scripts in a separate directory
and reported exit status zero; that parent receipt is a separate artifact.

These controls can detect implemented algebraic mistakes in their covered
cases. They supply no outward floating enclosure, universal theorem proof,
native training result, game result or new empirical harness credit. The
theory author's checks are not relabeled independent reviews.

## Safest executable interpretation

The prospective native contract uses immutable float64 features, masks, masses
and initial policy head. Its actual categorical law must be the law recorded
in the importance denominator. A deterministic SplitMix64 stream is a
reproducible realization of the declared ideal sampling experiment; it does
not itself prove iid randomness. The accepted C01 construction realizes
proposal masses on `S=2^53` integer cells and uses `q_i=k_i/S` for both selection
and correction, while quantifying departure from R04's real optimum.

The CPU check occurs before a new atomic update. Completing that update and
serialization may exceed the requested budget; actual whole-child CPU remains
the measured resource. Fixed-update and CPU-limited panels remain separate
estimands. No theorem in this audit imports a Gaussian MCTS approximation,
strongly convex SVRG convergence theorem or neuroscience mechanism into the
Quartz experiment.

No further generic audit is required before implementation. Remaining work is
the declared native consumer, source-bound replay, actual learning/cost and
decision observations, followed by a scope-correct outcome decision.
