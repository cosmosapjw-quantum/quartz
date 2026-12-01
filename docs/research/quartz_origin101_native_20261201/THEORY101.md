# Origin101: compiling metacognitive readout and separating memory from computation

## Contract, provenance and status

This packet extends Origin100 at commit 409efc35a4dbc7f94d221257ab9b6cf9c580d779. The user-selected scope is theory R01–R10 followed by coding C01–C10; this constructor supplies R02–R05/R07 material for the parent's independent R06 and later coding integration. It does not select a production default or start an arena.

The fixed object is a separate metacontroller acting over the same MCTS evaluator. Frozen NN_MODELS100.json and neural100.py define the reference semantics, including all proof-safe paid candidates, explicit missing returns, GEOM continuation decisions, and Python round(score,12) with tie key (is_baseline,-action_id). Existing 211 active root receipts are implementation/calculation fixtures, not new payoff observations.

Signed actor payoff is Y∈[-1,1]; physical evaluator calls C are distinct from visits. The historical fitting function options95.fit stores targets (ΔY,ΔC/16), so v=(1,-0.16) corresponds exactly to ΔY-0.01ΔC. This normalization is preserved. Readout CPU is separately measured; zero new evaluator calls does not imply zero computational cost. No physical c,ℏ,k_B is set to one: the variables here are normalized game utilities and algorithmic costs.

All propositions below are derived for their stated real-arithmetic objects. THEORY_CHECKS101.json records finite exact/numerical checks. Full Rust integration and fresh game performance remain separate C-stage obligations. No novelty or universal MCTS convergence claim is made.

## Route A: exact projection of the frozen two-output head

Let x_a∈R^p be the paid-state feature vector for admissible action a and b the existing GEOM recommendation. Write d_a=x_a-x_b. At the selected prefix stage the frozen model supplies M∈R^(p×2), P∈R^(p×p), S∈R^(2×2). For the DIAG_LCB gate put S_g=diag(diag S); for NET_LCB use S_g=S. The code's working mean and dispersion are

μ_a=d_a^T Mv,
z_a=(d_a^T P d_a)(v^T S_g v),
V_a=max(0,z_a).

### Proposition A1: compile the objective, preserve its moments

Define once per model/stage

β=Mv,  ρ=v^T S_gv.

Then μ_a=d_a^Tβ and z_a=ρ d_a^TPd_a exactly over the reals. Put P_s=(P+P^T)/2 and S_{g,s}=(S_g+S_g^T)/2. If column-stacked two-output coefficient uncertainty has working covariance S_{g,s}⊗P_s, these are also the mean and variance of the same scalar utility projection, because antisymmetric parts vanish in real scalar quadratic forms. The stored floating matrices have tiny asymmetry; this covariance interpretation uses symmetric parts mathematically and does not instruct the implementation to symmetrize its numerical inputs. No Gaussian assumption is needed for the two moment identities. In particular any declared squared-error Bayes risk, Var(U)+(E[U]-t)^2, is unchanged by the projection.

Proof: associativity gives d^T(Mv)=(d^TM)v. The covariance identity follows by expanding the scalar variance sum Σ_ijrs d_i v_r d_j v_s P_ij (S_g)_rs and factoring the two sums. This preserves the already fitted model; it does not re-estimate M,P,S, change output normalization, or establish that the working covariance is calibrated under adaptive game trajectories.

The native score is consequently

LCB: s_a=μ_a-sqrt(V_a);
ENTROPIC: s_a=μ_a-V_a;
MEAN: s_a=μ_a.

The base has d_b=0 and score exactly zero. DIAG_LCB's discarded output covariance is an inherited model choice, not an assertion that payoff and future cost are truly independent.

### Proposition A2: remove unused predictive calculations in PAID_PRIOR

The actual PAID_PRIOR feature vector is (P_a,V_a,observed_a,q_a,lo_a,hi_a,geometry_a). Its frozen spec is CORE and its dimension is12. Although neural100.features computes auxiliary first-return mean and dispersion before this vector, neither appears in PAID_PRIOR's returned vector. Those auxiliary evaluations can therefore be omitted without changing the real feature map. The dimensions of the other two frozen heads are17 and27; their predictive features must remain.

n_a=0 means an unobserved empirical return, encoded by observed_a=0 with the declared fallback q and residual convention. It does not mean zero prior probability and is not permission to remove the candidate.

### Conditional floating-point decision certificate

Associativity over R is not bitwise associativity. Let s_a^Py denote the actual finite Python reference score immediately before round(score,12). A native approximation ŝ_a certifies reference parity only when a bound e_a encloses s_a^Py, not merely the ideal real score: e_total must include native-to-real error, real-to-Python error, and outward endpoint computation. Thus s_a^Py∈[ŝ_a-e_a,ŝ_a+e_a] must be justified with outward-enclosing endpoints. Let Q be the actual reference monotone rounding operation on these finite score bounds, with NaN/overflow excluded, and t_a=(a=b,-a) its fixed tie priority. Define lower/upper keys

K_a^-=(Q(ŝ_a-e_a),t_a),  K_a^+=(Q(ŝ_a+e_a),t_a).

If one candidate's lower key dominates every other candidate's upper key, its reference winner is certified. When no candidate satisfies this condition, use a reference-compatible fallback rather than infer equivalence from a small observed residual.

Useful error propagation: if |μ̂-μ|≤E_μ and |ẑ-z|≤E_z, max(0,·) is1-Lipschitz and |sqrt(u)-sqrt(v)|≤sqrt(|u-v|) for u,v≥0. Hence

|ŝ_LCB-s_LCB|≤E_μ+sqrt(E_z),
|ŝ_ENTROPIC-s_ENTROPIC|≤E_μ+E_z.

For d̂=d+e, η=||e||_1, coefficient errors ||β̂-β||_∞≤e_β, ||P̂-P||_max≤e_P, |ρ̂-ρ|≤e_ρ, one admissible real-arithmetic bound is

E_μ≤η||β||_∞+||d̂||_1 e_β,
E_z≤e_ρ ||P̂||_max||d̂||_1²
 +|ρ|e_P||d̂||_1²
 +|ρ|||P||_max η(||d̂||_1+||d||_1).

Actual arithmetic rounding bounds must additionally be included. These inequalities make the unproved input-error obligations explicit; they do not certify unspecified libm, fsum, BLAS or Rust rounding implementations.

A fixed1e-10 near-tie guard can be a workload-verified engineering contract, but the finite residuals below are not a uniform proof for all API inputs. Moreover round(x*1e12)/1e12 is not generally Python round(x,12): x=6.5e-12 gives6e-12 for the scaled expression and7e-12 for Python's reference operation on that binary float. Preserve this counterexample in parity tests.

## Route B: retain failed discounting without increasing same-state purchase

For a fixed paid root let action a have n_a≥0, |w_a|≤n_a. A future batch has k>0 backed returns with sum s_a∈[-k,k]. Define

q_a(δ)=(δw_a+s_a)/(δn_a+k),
L_a(δ)=(δw_a-k)/(δn_a+k),
U_a(δ)=(δw_a+k)/(δn_a+k).

Fixed action-specific proof clamps c_a(x)=max(lo_a,min(hi_a,x)) are monotone.

### Proposition B1: nested attainable intervals

For every δ≥0,

∂δ L_a = k(w_a+n_a)/(δn_a+k)² ≥0,
∂δ U_a = k(w_a-n_a)/(δn_a+k)² ≤0.

The clamped lower bound is therefore nondecreasing and the clamped upper bound nonincreasing. For incumbent b and rival r the guard margin

G(δ)=c_b(L_b(δ))-c_r(U_r(δ))

is nondecreasing, even when b and r use different fixed clamps. Thus, for any fixed margin ε≥0 and δ≤1,

[G(δ)>ε] ⇒ [G(1)>ε].

Proof: differentiate the positive-denominator rational bounds, use |w|≤n, and compose with each monotone clamp. Subtracting the nonincreasing rival upper bound preserves the result. n=0 implies w=0 and constant raw endpoints; proof-induced constant intervals are included.

This sharpens Origin100 NEXT100's caution about clamp monotonicity: different fixed clamps do not invalidate monotonicity in δ. It does not compare frequencies on different policy trajectories, and it does not cover proof bounds that themselves change with δ.

### Proposition B2: guard-preserving retention

Let δ0(x)∈[0,1] be any function of paid state fixed before the new batch. Define

δ_h(x)=1 if G(1)>ε; otherwise δ0(x).

Then the guard test G(δ_h)>ε is exactly the pooled guard G(1)>ε. Consequently H50, defined by δ0=1/2, preserves the pooled buy/skip decision on every common paid state.

Proof: in the first branch δ_h=1. In the second branch, B1 gives G(δ0)≤G(1)≤ε. Thus both buy. This is a new piecewise controller, not a claim that a globalδ=.5 readout can use aδ=1 certificate unchanged.

A direct equivalent API is readout_delta=.5 with guard_delta=1, together with an explicit rule that a pooled guard returns the incumbent. Cost equivalence additionally requires that forced arm order, k, search/evaluator state, seeds, caches and forced-tree update policy do not depend on readout_delta. Under those conditions the same non-skipped batches have identical physical calls and sufficient statistics. The first different played action can change later trajectories and future costs; full-game costs are not certified equal.

This mutation rescues the fresh-memory readout component from failed D50 while preserving the successful pooled skip mechanism. It makes the experiment interpretable: on matched roots any changed recommendation arises from readout rather than from extra purchased evaluation. Prospective utility remains an empirical question.

### Actual readout changes can be located algebraically

Before clamps, the sign of q_r(δ)-q_b(δ) equals the sign of

H(δ)=δ²(w_r n_b-w_b n_r)
 +δ[k(w_r-w_b)+s_r n_b-s_b n_r]
 +k(s_r-s_b),

because the product denominator is positive. With fixed clamps, also split at the finitely many equations q_a(δ)=lo_a,hi_a. Each segment is constant, linear or quadratic after positive-denominator multiplication. This provides a finite same-data decomposition of discount effects. It does not use counterfactual returns for batches that were never computed.

The multi-game worker's RETENTION_DIAG101 is a separate empirical input:1581 raw receipts collapse to552 same-state contexts, and52 have a pooled-only guard;48 of those include observed increments. H50 versus pooled readout differs at19 observed contexts. Missing increments remain missing and no game-payoff advantage follows from these counts.

## Route C: a robust decision game and exact lazy evaluation

The third route interprets the scalar working dispersion as an explicit uncertainty set, then derives a cheaper exact algorithm and a distinct alternative policy.

Assume P_s=(P+P^T)/2 is positive semidefinite andρ≥0. Let BB^T=ρP_s and define the coefficient set

E={β+Bz: ||z||_2≤1}.

### Proposition C1: LCB is a support-function robust advantage

For d=x_a-x_b,

min_{θ∈E} d^Tθ=d^Tβ-||B^Td||_2
 =d^Tβ-sqrt(ρd^TP_sd).

Proof: d^TBz is minimized by z=-(B^Td)/||B^Td|| when nonzero; Cauchy–Schwarz gives the lower bound and this z attains it. If B^Td=0 every z has the same projection. The actionwise LCB thus chooses the largest worst-case advantage over the fixed baseline within this declared ellipsoid.

This is a pure-action robust optimization against a coefficient adversary. It is not game-tree minimax, a minimax theorem for mixed strategies, or a calibrated confidence statement. The unit ellipsoid is not automatically a chosen posterior credible region. ENTROPIC's quadratic variance penalty does not have this fixed-radius ellipsoid support interpretation.

### Proposition C2: safe mean screening

For every gate with a nonnegative risk penalty, s_a≤μ_a. Start with the base key (Q(0),True,-b), and process candidates in decreasing mean upper key. If

(Q(μ_a),a=b,-a) ≤ current_best_key,

the candidate cannot replace the current best and its quadratic dispersion need not be evaluated. Otherwise evaluate its score and update the best.

Proof: monotonicity of Q and the identical tie priority imply score_key(a)≤mean_upper_key(a). The stated comparison excludes a future winner. The argument is inductive as the current best increases. It also covers ENTROPIC and mean-only scoring. No covariance independence assumption is used for the inequality beyond the implemented nonnegative clamp.

With A admissible actions and p features, projected means cost O(Ap), sorting O(A log A), and quadratic forms only O(Kp²) for K surviving actions, versus O(Ap²). For PAID_PRIOR, omitting unused auxiliary predictions additionally removes its24-dimensional auxiliary quadratic forms. The savings concern controller computation, not extra NN calls.

Finite floating arithmetic must use the same numerical mean/round/tie semantics or certified mean-upper and best-lower enclosures. Screening with an approximate mean that is not actually an upper bound can invalidate the proof. The native implementation therefore needs its near-boundary fallback contract and full parity tests.

### A distinct alternative: minimax surrogate regret

Within the same ellipsoid, the worst-case regret of selecting b is

R(b)=max_a [(x_a-x_b)^Tβ+||B^T(x_a-x_b)||_2].

Proof: finite max overa commutes with sup overθ; each linear support is attained as above with the opposite sign. Selecting argmin_b R(b) solves the pure-action worst-case regret problem for this fitted model. It is generally different from maximizing LCB advantage over the original GEOM baseline. This route is a genuine different policy, not a renamed native port.

On76 saved contexts the minimax-regret policy differs from the fixed reference on37/38/39 contexts for PAID_PRIOR/PC_ADD/PC_JOINT. One PAID_PRIOR example changes action25 to16 and reduces model worst-case regret0.1586660507→0.1316577678. These are surrogate-model values; no unseen continuation payoff is inferred. The alternative remains a future candidate requiring fresh calibration and matched game experiments. Current native port keeps the reference policy and uses only exact lazy evaluation.

## Executed checks and their independence

The actual command was:

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/cosmosapjw/quantum/research/quartz_kinetic33_env_20261126/bin/python docs/research/quartz_origin101_native_20261201/theory_checks101.py

It exited0. The script ran1.45s (process receipt1.63s) and made no evaluator calls.

- Exact fractions:2500 independently generated bounded snapshots;40000 interval-nesting comparisons;12500 hybrid purchase-equivalence checks;12500 gap-polynomial checks. Fixed distinct proof clamps and n=0 were included.
- Historical NN fixtures:211 actual active receipts deduplicated to76 complete contexts; three frozen heads tested on every context. All reference/projection/screening action comparisons matched. Maximum scalar score discrepancy2.220446049250313e-16, with shared Python feature construction.
- Each head had2789 nonbase candidates. The projected mean screen avoided2303/2414/2413 quadratic forms (82.57%/86.55%/86.52%); these are arithmetic operation counts, not measured Rust time.
- The tested coefficient dispersion matrices were positive definite; minimum eigenvalues across stages were approximately0.00299,0.00298,0.00298. Workingρ ranged0.3225–0.3343.
- Constructed robust support-function adversaries attained the lower bound to maximum residual1.11e-16.
- Explicit scaled-round12 counterexamples were retained.
- Wolfram independently returned{0,0,0} for the lower derivative, upper derivative and gap-polynomial residual. Its context search had no mathematical model result; only the evaluator output supports this check.

The author's checks are not the independent R06 review. Shared reference features isolate the algebraic projection; they do not certify full Rust feature construction or libm equivalence. Full native API parity and matched CPU work belong to C06/C08. Exact code/input hashes are in THEORY_CHECKS101; saved contexts and raw tool receipts are in RUN/theory101.

## Primary literature and source-to-target map

LITERATURE101.json and RUN/theory101/literature_raw101.json preserve actual Exa, SciSpace, Parallel and Wolfram calls/results.

1. Tuisov, Search as Computation Allocation, arXiv2607.27871v1 (2026-07-30), introduction and root VOC equations41–46: terminal decision value differs from generic information gain. Reused as current metareasoning context, without assuming its observation model for native MCTS.
2. Sezener and Dayan, Static and Dynamic Values of Computation in MCTS, UAI2020/PMLR124, definitions1–2 and VOC: define which terminal/continuation target the metacontroller values. Their Gaussian observation assumptions are not imported.
3. Goldfarb and Iyengar, Robust Portfolio Selection Problems, Mathematics of Operations Research28(1),2003, uncertainty sets and SOCP construction: ellipsoidal robust optimization supplies contextual precedent; PropositionC1 is fully proved here for coefficient uncertainty.
4. Dao and Peter, Boosting MCTS with Free Energy Minimization, arXiv2501.13083 and DOI10.1162/neco.a.31: an active-inference MCTS comparator. We preserve our explicit utility signs and do not transport an epistemic term without reconciling its generative-model and optimization conventions.
5. Dam et al., MCTS with Uncertainty Propagation via Optimal Transport, ICML2025/PMLR267: a distinct Gaussian/Wasserstein backup for stochastic/partially observed problems. Deferred because this unit preserves native backup/evaluator semantics.

## Constructive disposition

A: adopt algebraic projection, remove unused PAID auxiliary work, and verify native arithmetic/tie behavior.
B: adopt H50 as a prospective failed-component mutation only after the coding API and same-state tests confirm the declared independence of forced computations fromδ.
C: adopt safe screening as behavior-preserving optimization; retain minimax surrogate regret as an explicitly different future candidate. Its observed surrogate improvement is not game evidence.

These routes preserve a separate controller, historical failure provenance, fixed evaluator comparisons and a statistical-physics/information-theoretic interpretation. They produce callable computational forms rather than a broad no-go. Remaining obligations are actual implementation parity, cost measurement, independent review and fresh-family payoff experiments.

## R06 adopted precision corrections
Independent proof review reconstructed the main claims and exposed two precision obligations. The covariance interpretation now uses symmetric parts of stored matrices, without changing frozen production coefficients or numerical operations. Reference-parity enclosures now explicitly target the implemented Python score, including both arithmetic paths and outward endpoint error. Independent exact-rational LDLT and boundary fixtures are in REVIEW_THEORY101/independent_theory101. These corrections add no new game evidence.
