# Origin94 independent R6 review

## Verdict and review boundary

**Accept the mathematical packet under its declared assumptions; two concrete numerical defects were found and repaired in one bounded episode. No remaining material R6 blocker was observed in the reviewed objects.** Parent owns claim admission and subsequent C9 implementation review. This is one fresh reviewer pass, with targeted verification of the repairs, not a recursive review.

Reviewed constructor objects: `theory/THEORY94_AGENT.md`, `theory/theory94_kernel.py`, and `theory/check_theory94.py`. Raw source contracts and proofs read directly: `QUARTZ_THEORY_CONTRACTS.json`; `derivations/JOINT_LAW_OCCUPANCY_AND_EXPERIMENTS.md` §§1–3; `derivations/control/CONTROL_QUOTIENT_THEORY.md` §§2–4; and `prelude/bo/BO_FRG_PRELUDE.md` §3. Original attachment source was not modified. No remote mutation, policy publication, or game run was performed.

Final reviewed kernel SHA-256: `b4db67ca3cf4c7b3c8970ccf94d2f943fe0734899e66102f12fdaa1d8aab106d`.

## Findings and constructive closure

### R6-01 — inconsistent numerical covariance support: fixed

**Object:** original `contrast_projection`, independent default Moore–Penrose inverses for the full and compressed observation covariance; absolute joint PSD tolerance.

**Evidence:** take target covariance D=(1), observation covariance S=diag(1,10^-16), cross covariance C=(0,10^-8), compression T=(0,1), and target contrast v=(1). The full joint covariance is exactly G G^T for rows G=((0,1),(1,0),(0,10^-8)). Hence it is PSD and both full and compressed innovation variances equal 1, giving E_T=0 exactly. The original code discarded the small full-covariance direction but retained it after compression and raised `ArithmeticError: Projection produced a non-PSD defect`.

Conversely D=(1), S=(0), C=(10^-5) has a negative joint principal determinant −10^-10 and violates ker(S)⊆ker(C). The original absolute tolerance admitted this impossible Gaussian law and returned zero lost innovation with a supplied-Gaussian evidence label. These are implementation errors; the source B2 theorem is valid.

**Repair observed:** covariance units are standardized; exact zero-variance rows must have zero covariance; the joint correlation matrix is checked; full and compressed projections use one whitened numerical support; E_T is formed as a residual Gram matrix. The returned record now exposes rank/PSD tolerances and discarded cross covariance and describes a floating projection on the declared numerical support. Both failure fixtures and a separate rank-deficient observation fixture pass the independent checks.

**Residual scope:** the result is a floating support approximation. Its numerical rank choice is not an exact-support theorem or a certificate for target information deliberately omitted by that approximation. This scope is now explicit and does not block the present reference implementation.

### R6-02 — entropic score lost its small-beta limit: fixed

**Object:** original `entropic_certainty_equivalent` minimum-shift exp/log evaluation.

**Evidence:** with probabilities (1/2,1/2), values (0,2), and beta=10^-20, the exact score is 1−log(cosh(beta))/beta, which rounds to 1 in ordinary floating precision. The original implementation returned 0 because both exponential weights rounded to their unperturbed values. Thus the algebraic formula was correct while its evaluation failed near the risk-neutral limit.

**Repair observed:** accepted probabilities are normalized; the small-beta branch evaluates the mean exponential correction using `expm1`, `fsum`, and `log1p`; the large-beta branch keeps the stable minimum shift. The independent small-beta regression returns 1. Exact zero probability retains zero tilted mass, checked using an irrelevant −10^6 outcome.

## Mathematical checks and their independence

**Net-risk covariance — derived and independently checked.** The affine contrast v=(1,−lambda) gives v^T Sigma_mean v, including −2 lambda Sigma_YC. The same expression with predictive covariance answers a different risk question. An exact matrix-normal fixture with output covariance [[4,2],[2,9]], h=1/5, and lambda=1/3 gives mean-posterior variance 11/15 and predictive variance 22/5. The Gaussian tail claim is conditional on the Gaussian model; Cantelli uses finite variance only. Payoff/call units and the signed future-cost difference are consistent.

**Common-law retention — derived and independently checked.** The LP and positive-part dual follow from one bilinear game on a compact policy box and the simplex of complete law vertices. Columns already contain context mass. For A=((1/2,−1/2),(−1/20,1/10)), exact enumeration of all four deterministic policies gives optimum 0; p=(1,11/12) gives randomized value 1/24. A dual mixture (1/6,5/6) gives the same 1/24. Thus a native deterministic restriction cannot inherit the randomized optimum by thresholding. The constructor explicitly preserves that distinction.

**Gaussian compression — derived and independently checked.** For M=E[D|Y] and N=E[D|TY], the tower property yields N=E[M|TY], hence E_T=Cov(M−N) is PSD. Exact joint PSD implies ker(S)⊆ker(C). For a Gaussian law, zero innovation defect also matches the conditional covariance, giving equality of conditional target laws almost surely on the observation support. A scalar contrast applies v^T E_T v. Since ∂_tau KG=phi(|delta|/tau), the loss is bounded by (tau_full−tau_compressed)/sqrt(2 pi), hence by sqrt(v^T E_T v/(2 pi)). A separate exact singular fixture gives full innovation 5, compressed innovation 4, and loss 1. An independently integrated positive-part Gaussian fixture agrees with the code to approximately 1.74×10^-14 absolute error. The integral is numerical evidence for that fixture; the derivative/projection argument supplies the general result.

**Change-event advantage — derived and independently checked.** Partitioning the same coupled law on the change indicator gives p m−lambda c only when the unchanged-action event has zero downstream paired contrast. Identical action labels alone do not imply this when resident cache/tree state changes. The packet explicitly requires the same continuation and coupling and gives the missing (1−p)m0 term otherwise. In an exact no-change fixture, a three-call future saving and one paid acquisition at lambda=1/100 give +1/50, whereas the inapplicable change-only expression gives −1/100. The covariance term in the predictive variance is retained. Natural exposure is required to estimate the event rate; changed-only continuations identify the conditional effect.

**Gibbs formulas — derived and independently checked.** For a finite law and beta>0, substituting Q* proportional to P exp(−beta M) gives E_Q M+KL(Q||P)/beta = rho_beta(M)+KL(Q||Q*)/beta; the minimization and sign are correct. For P=(1/3,2/3), M=(−1,2), beta=log 2, exact Q*=(4/5,1/5), and the variational identity was checked against Q=(1/2,1/2). The separate entropy-regularized action-selection identity requires positive temperature and a finite enabled-action set. These two uses of Gibbs algebra have different optimization variables.

**Student posterior qualification — derived; implementation lineage not independently re-read in R6.** A nondegenerate finite-degree Student density has polynomial tails. On the negative tail, exp(−beta m)|m|^(−nu−1) has infinite integral for every beta>0. Its exact entropic certainty equivalent is therefore −infinity, even when its variance exists. The final packet explicitly marks the Gaussian mean−beta variance/2 formula as exact only for the declared Gaussian law, or as a working approximation to the Student posterior. An explicitly finite posterior/bootstrap law remains covered by the finite Gibbs formula. Source-level confirmation of which posterior a deployed policy83/94 path uses belongs to parent source integration and the requested later C9, not to this proof of the tail fact.

**Control and occupancy — proof reviewed under stated hypotheses.** The finite quotient requires enabled labels, stop rewards, expected paid cost, and pushforward transitions. Max is nonexpansive on the matched label set, giving E_H=epsilon_H and E_j=max(epsilon_j,eta_j+E_{j+1}); applying the same induction to the lifted reduced policy gives regret at most 2E_j. The performance-difference identity telescopes under candidate occupancy. Replacing it with reference occupancy requires the stated transfer input; the raw source correctly restricts p m specialization to unchanged acquisition semantics. No empirical whole-game guarantee follows from these finite-model proofs alone.

## Executed evidence and closure

Independent command: `python -B origin94_work/review/review94_checks.py`, actual exit 0. `REVIEW94_CHECKS.json` records **11 selected checks, 11 passed, 0 failed**, with exact-rational, numerical-integral, and implementation checks distinguished. These are independent calculations authored by this reviewer, not merely a rerun of the constructor's assertions. The constructor reports its own 33 named checks separately; those are not counted as independent reviewer checks. `REVIEW94_CHECKS_BEFORE_ENTROPIC_REPAIR.json` preserves the observed small-beta failure after the covariance repair. Constructor `PROJECTION94_FAILURES.json` and `ENTROPIC94_FAILURES.json` preserve its corresponding pre-repair receipts.

The reviewed proof scope supports R6 admission under its explicit finite/Gaussian/model assumptions. It does not establish posterior calibration, coverage of empirical robust vertices, native semantic equivalence, tournament improvement, or the project's P2 target. No new general no-go claim is made. C9 has not been executed by this R6 task.

`skill_context_used`: PhysMath Research Loop 1.3.0, package c43/physmath-research-loop, SKILL.md; references/THEORY_LOOP.md R6; references/POLICY_INTEGRATION.md; references/SUBAGENT_MODE.md. All were actually read. Selected-stage boundary, finite review, protected raw sources, typed numerical identity, and parent-owned admission were applied. No recursive delegation.
