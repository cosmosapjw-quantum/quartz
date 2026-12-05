# Quartz next-cycle literature and constructive candidates

Research date: 2026-12-06, Asia/Seoul. Delegated task: primary-source literature, theory-to-code candidates, and independent finite checks. No remote workstation edits, game execution, neural training or publication occurred in this delegated task.

## Finding and immediate priorities

The attached Origin156 record supports separating memory as an offline teacher from memory as a live search controller. NEXT157_SPEC explicitly prioritizes **M teacher → common F deployment**, then **PC cache-only comparison against P**, before attributing Q's training cost to algebraic gradients. This ordering preserves the original root-decision-quality-per-paid-computation objective. It avoids confounding a faster training graph, a changed target and a different deployment controller.

Three useful additions are executable without importing a new global MCTS theorem: (i) cost-aware, objective-preserving sampling for heterogeneous training or teacher-generation work; (ii) an uncertainty-charged exponential teacher update whose estimated value improvement is bounded; (iii) an explicit gradient-error budget for selecting a compact replay subset. These complement the required F/M/G/P/PC/Q comparison rather than replacing it.

Broad free-energy backup, Tsallis regularization, Sezener–Dayan computation value, Mattar–Daw replay, approximate-cache decision margins and nonmyopic complementary probes are already present in the supplied record. They should be reused with attribution. The new work should be the explicit native consumer, its cost boundary and a discriminating experiment.

## Corpus scope and novelty boundary

Read: Origin156 NEXT157_SPEC, THEORY156, MCTS_FOUNDATIONS156; FRG–Quartz R2_R3_PRIOR_AND_LITERATURE; root application evidence. A case-insensitive scan covered all Markdown files under `evidence/frg_quartz_focus_20261205`, excluding duplicated `review/R05_sources`. It found 20 Sezener occurrences, 7 Mattar, 9 Daw, 18 thermodynamic, 1 Tsallis and 1 Gumbel. It found no literal occurrences of Kaufmann, Koolen, Callaway, Expert Iteration, control variate, conformal, mirror descent, empirical Bernstein or coreset. This is a bounded text search, not a semantic proof of novelty across all prior Git history. The candidate constructions below are **provisional new combinations relative to the scanned evidence**; root integration must check the full current repository.

The inherited ten Origin156 constructions are immutable evaluator capability, residual-aware amortization, exact masked head pullback, sample Gram arithmetic, whole-segment inactive-hinge certificate, SPD-metric halfspace projection, cached hidden/value substitution, optimal-stopping retention, causal product traces and a coupled-state contraction. Repeating their definitions is not a new theoretical step.

## Ten checked primary sources and their application boundaries

### 1. Root best-action identification

Kaufmann and Koolen, *Monte-Carlo Tree Search by Best Arm Identification* (NeurIPS 2017), [primary PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/a6d259bfbfa2062843ef543e21d7ec8e-Paper.pdf).

The model fixes a finite max/min game tree and independent bounded leaf oracles. Valid leaf confidence intervals propagate by max of lower/upper endpoints at MAX nodes and min at MIN nodes. A root best-arm procedure selects a current best and optimistic challenger, then queries a representative leaf. Their fixed-confidence guarantees depend on those oracle assumptions. Quartz can use interval propagation for independently evaluated fixed teacher roots. Reusing an old deterministic neural output does not add a new independent observation, and a changing rollout policy does not meet the fixed-oracle condition automatically.

### 2. Convex regularized search

Dam et al., *Convex Regularization in Monte-Carlo Tree Search* (ICML 2021), [primary PDF](https://proceedings.mlr.press/v139/dam21a/dam21a.pdf).

The local regularized value is the convex conjugate `max_p p·q − τΩ(p)` and the maximizing policy is its gradient under strong convexity. Their analysis concerns their backup, sampling policy and regularized target. Quartz can use the local convex program to produce a separate teacher candidate while preserving PUCT as the baseline. Regularization can change the target, and must be charged computationally. The paper's rate does not transfer to unchanged Quartz PUCT merely by adding an entropy feature.

### 3. Thermodynamic bounded rationality

Ortega and Braun, *Thermodynamics as a theory of decision-making with information-processing costs* (Proceedings A 2013), [primary preprint](https://arxiv.org/html/1204.6481v2), [publisher](https://royalsocietypublishing.org/doi/10.1098/rspa.2012.0683).

Their finite-action KL-penalized utility provides the exponential change from a prior policy. For Quartz, payoff and algorithmic information price share a declared payoff unit, and the price is not a measured physical temperature. A correct implementation normalizes with `Z=Σ_a p0(a) exp(q(a)/τ)`; the extracted preprint corollary contains a normalization inconsistency if its displayed unweighted Z is copied literally. Derive the implementation from the normalized variational identity below. Zero prior support cannot be created by this update; exploration support must be explicitly chosen beforehand.

### 4. Static versus dynamic computation value

Sezener and Dayan, *Static and Dynamic Values of Computation in MCTS* (UAI 2020), [primary PDF](https://arxiv.org/pdf/2002.04335); metadata cross-checked through [SciSpace](https://scispace.com/papers/static-and-dynamic-values-of-computation-in-mcts-2vpb9zrroh).

Placing posterior expectation before or after future maximization yields different computation values. The dynamic construction accounts for possible future policy revisions. The paper explicitly describes its practical treatment of nonstationary rollout returns with an independence/stationarity approximation. Quartz should retain coherent joint conditional samples when evaluating multi-probe options and estimate controller overhead. A myopic negative score is insufficient to exclude a complementary pair. These principles already occur in the supplied FRG evidence and are reused here.

### 5. Need and gain in replay

Mattar and Daw, *Prioritized memory access explains planning and hippocampal replay* (Nature Neuroscience 2018), [primary author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/).

Their exact decomposition treats an update changing the policy at one state. The gain uses action values under the new policy, while expected discounted visitation supplies need. The familiar product is not automatically exact for a neural parameter update that changes many states. Quartz can evaluate a state-local candidate, or use the multi-state identity given below. The successor matrix needs an appropriate transition kernel; board similarity alone does not determine it. A loss-gradient surrogate for gain is a new engineering approximation, to be calibrated against actual play.

### 6. Learned metareasoning

Callaway et al., *Learning to select computations* (2018), [primary author PDF](https://cocosci.princeton.edu/papers/callawayLearningToSelect.pdf).

Bayesian metalevel policy search combines myopic information value, perfect information value, subset information value and cost. The information-feature coefficients form a simplex, while the cost coefficient accounts for a computation sequence. This supplies an interpretable small controller rather than requiring a large model. Quartz can fit these features from historical source-bound outcomes, keeping code paths and unavailable observations explicit. Bounds are valid only for the underlying coherent belief model; fitted features are predictors until calibrated. Training and invocation costs remain part of the comparison.

### 7. Search as a neural teacher

Anthony, Tian and Barber, *Thinking Fast and Slow with Deep Learning and Tree Search* (NeurIPS 2017), [primary PDF](https://papers.nips.cc/paper_files/paper/2017/file/d8e1344e27a5b08cdfd5d027d9b8d6de-Paper.pdf).

Expert Iteration alternates search-derived targets and an apprentice network, feeding the apprentice back into the next expert. Root visit-distribution cross entropy retains more information than a chosen-action label. The paper distinguishes expert improvement and apprentice imitation gaps. This is direct motivation for M-teacher/F-deployment. For Quartz, targets must still preserve actual legal support, mass and action mapping; a low target loss alone does not show better decisions. Compare models at common deployment search and include total target-generation plus fit costs.

### 8. Low-budget policy improvement

Danihelka et al., *Policy improvement by planning with Gumbel* (ICLR 2022), [primary author PDF](https://davidstarsilver.wordpress.com/wp-content/uploads/2025/04/gumbel-alphazero.pdf), [venue](https://openreview.net/forum?id=bERaNdoegnO).

The deterministic-bandit construction samples a candidate set without replacement using a Gumbel vector, then reuses the same vector in selection after a monotone value transform. Its proof depends on that coupling. Completed-value targets preserve information for unvisited actions under additional value assumptions. This suggests a scarce-budget teacher reserve. Independent resampling for selection breaks the stated pathwise argument; noisy MCTS values require their own treatment. OpenReview PDF fetch returned a verification page, so the accessible author PDF supplied the mathematical evidence.

### 9. Heterogeneous gradient costs

Chen et al., *HeteRSGD: Tackling Heterogeneous Sampling Costs via Optimal Reweighted Stochastic Gradient Descent* (AISTATS 2023), [primary PDF](https://proceedings.mlr.press/v206/chen23i/chen23i.pdf).

The efficiency objective multiplies expected sampling cost by gradient variance. Its optimal probabilities are obtained by a scalar root solve; practical versions estimate gradient magnitudes and costs and mix with uniform exploration. Asymptotic and finite-time optimization claims require the paper's regularity conditions. Quartz can instead adopt the finite conditional allocation identity derived below, using actual current head gradients and measured game/lane cost. Unknown historical gradient norms remain missing rather than being replaced by wins. Cost estimates and probability calculation are themselves charged.

### 10. Gradient matching for compact training

Killamsetty et al., *GRAD-MATCH: Gradient Matching based Data Subset Selection for Efficient Deep Model Training* (ICML 2021), [primary full text](https://arxiv.org/html/2103.00123v2), [publisher PDF](https://proceedings.mlr.press/v139/killamsetty21a/killamsetty21a.pdf).

The method chooses weighted subsets whose gradients approximate a full training or validation gradient, using orthogonal matching pursuit. Its convergence statements include explicit convexity, smoothness or bounded-gradient hypotheses. Quartz should target the training gradient, keeping the final heldout panel unused. For its small head, per-example gradients and their Gram matrix are available cheaply. The directly applicable statement is a one-step error bound, not generic nonconvex convergence. Recompute or bound mismatch after the representation changes and include selection overhead.

## Constructive derivations for native consumers

### A. Cost-aware sampling that preserves the chosen objective

Fix the current parameter and the pre-sampling information. Let the objective gradient be `μ=Σ_i w_i g_i`, with nonnegative fixed weights summing to one, expected costs `c_i>0`, and positive sampling probabilities on every nonzero weighted gradient. Draw `I~p` and return `G=w_I g_I/p_I`. Then

`E[G]=μ`, and `E||G−μ||²=Σ_i a_i/p_i−B`, where `a_i=w_i²||g_i||²` and `B=||μ||²`.

For iid draws at this fixed parameter, averaging m gradients divides this variance by m, and expected cost is `m C`, `C=Σ p_i c_i`. Thus the relaxed cost to achieve a specified mean-square error is proportional to

`J(p)=C(Σ_i a_i/p_i−B)`.

Take `S=Σ a_i/p_i`. The interior stationarity condition of J subject to Σp=1 is `c_i(S−B)−C a_i/p_i²+λ=0`. Multiply by p_i and sum: `λ=CB`. Consequently

`p_i=sqrt(a_i/(κ c_i+B))`, with `κ=(S−B)/C≥0`,

and κ is the nonnegative scalar making Σp=1. The sum is decreasing in κ. Its value at κ=0 is at least one by the triangle inequality. When B=0, the formula reduces to `p_i ∝ w_i||g_i||/sqrt(c_i)`. The degenerate all-zero-gradient case permits any allocation; choose the baseline or terminate. Zero individual terms may be omitted only for this fixed-parameter algebra; production uses an exploration mixture to retain future observability.

To establish the global minimum rather than only stationarity, write `a_i=(p_i*)²(κc_i+B)` at this solution and `C*=Σp_i*c_i`. For any admissible p,

`J(p)=κ(Σpc)(Σ(p*)²c/p)+B(Σpc)(Σ(p*)²/p−1)`.

Cauchy–Schwarz gives `(Σpc)(Σ(p*)²c/p)≥(C*)²` and `Σ(p*)²/p≥1`. Since κ,B≥0, `J(p)≥κ(C*)²`. At p=p*, both inequalities are equalities and `J(p*)=κ(C*)²`. Thus the allocation is globally optimal for the stated conditional finite objective. This proof also handles κ=0 by its second term; the all-zero-gradient case was treated separately.

For an exploration mixture `p̃=(1−ε)p*+εr` with full-support r and ε∈(0,1), unbiasedness is unchanged when the denominator is p̃. Exact optimum status is lost, but `Σ a_i/p̃_i ≤ (Σ a_i/p*_i)/(1−ε)`. Use this explicit second-moment bound and measure actual J. If gradient and cost proxies replace their true conditional values, the allocation is a heuristic for J; unbiasedness still holds provided the actual sampling probabilities are used.

**Independent finite check:** `literature_cost_sampler_check.py` ran 24 seeded three-component/four-dimensional problems. For each, the scalar solution beat or matched all 12,561 interior grid allocations at mesh 1/160. Maximum normalization error was 2.22e−16, unbiasedness error 2.22e−16, KKT residual spread 4.89e−15. This supports the implementation of the algebra on these cases; the derivation establishes the stated fixed-gradient result. It supplies no measured game or training advantage.

**Quartz consumer:** preserve family/lane objective weights w separately from computational sampling p. Calculate g_i for a small current policy head, maintain cost estimates, use deterministic scalar bisection, record p and w/p, then compare fixed-error and whole-cost outcomes. Keep this separate from PC/P trajectory-parity tests. Live MCTS visits are not reweighted by this rule unless a new search algorithm is specified.

### B. Teacher exponential tilt with an explicit uncertainty charge

For a fixed finite legal action set, a normalized full-support baseline p0, utility estimates q and τ>0, maximize `F(p)=p·q−τ KL(p||p0)`. Define `pτ(a)=p0(a) exp(q_a/τ)/Z`, `Z=Σ p0 exp(q/τ)`. Direct substitution gives `F(p)=τ log Z−τ KL(p||pτ)`. Therefore pτ is the unique maximizer on that support, and comparison with feasible p0 gives

`q·(pτ−p0) ≥ τ KL(pτ||p0) ≥ 0`.

If true utilities satisfy `||q_true−q||∞≤δ`, then

`q_true·(pτ−p0) ≥ τ KL(pτ||p0) − δ||pτ−p0||1`.

This is an actionable accept/abstain margin when δ is established independently. It is not a strength theorem when δ is only a fitted guess. More generally use actionwise errors δ_a and charge `Σ δ_a|pτ(a)−p0(a)|`. Legal support and renormalization are part of the target identity. Use stable log-sum-exp; exact zero actions remain zero unless a declared exploration prior changes support. As τ→∞, pτ→p0; with a unique maximizer and positive prior support, τ→0 concentrates there.

**Quartz consumer:** a new M/F teacher mutation can offer a normalized policy distribution and a retained actionwise evidence vector. Values with unsupported error estimates remain experimental. This changes the target and must not be reported as a cache-only optimization or merged into F/M labels.

### C. Localized and distributed replay gain

For fixed finite MDP dynamics, γ∈[0,1), and policies πold,πnew, let `d(s)=Σ_a[πnew(a|s)−πold(a|s)]Qnew(s,a)`. Subtract the Bellman equations after adding/subtracting πold Qnew:

`Vnew−Vold=d+γ Pold(Vnew−Vold)`.

Hence `Vnew(s0)−Vold(s0)=Σ_s [(I−γPold)^−1]_(s0,s) d(s)`.

If the policy changes only at one state, this is the need×gain product. For a shared-network update it is a sum over all changed states. If each Qnew estimate has sup error δ_s, the total error is at most `Σ_s need_old(s) δ_s ||πnew_s−πold_s||1`. For undiscounted finite horizon use the time-expanded finite transition graph; the inverse/infinite-horizon formula at γ=1 is not available without transience.

**Quartz consumer:** replay scores may use train-only occupancy estimates and local policy changes as a cheap proxy, but the proxy must expose unknown Q and coverage terms. A memory policy affecting many roots cannot inherit a single-state neural replay certificate. This precise distinction prevents a neuroscience analogy from changing the search contract invisibly.

### D. A small-head coreset with a computational error bound

Let g be the full training gradient, ĝ the weighted subset gradient, and `||ĝ−g||≤ε` at the current parameter. Full and subset SGD candidates with common step η differ in parameter norm by at most ηε. For a frozen affine policy representation H, their logit difference has Frobenius norm at most `η ||H||op ε` (or a directly computed tighter Gram norm). This ties a coreset tolerance to teacher-output perturbation. If L is K-Lipschitz on the two candidates, `|L(θ−ηĝ)−L(θ−ηg)|≤Kηε`. A smoothness bound can alternatively compare both candidates to the current gradient, but should not silently replace the serialized candidate loss guard.

**Quartz consumer:** choose replay batches in head-gradient space, log the actual mismatch, retain the same base/proxy guard and final save/load check. Recompute the coreset after a hidden update or include representation-drift bounds. A tiny batch may be faster in full; measured total cost selects the route.

## Ten concrete proposed candidates, one per theory-stage addition

The stage labels are integration suggestions, not a claim that this delegated task completed R1–R10. Each requires current-repository semantic comparison. They recover useful components from failures without erasing their original outcomes.

| ID | New concrete construction | Reused useful component | Immediate code/experiment | Main failure boundary |
|---|---|---|---|---|
| LIT157-01 | Family-weighted exact cost–variance sampler with scalar κ solve | Existing multi-game outcomes and explicit head gradients | Separate w, p and w/p; test cost to a common gradient-error target | Historical wins cannot substitute for gradient variance; score overhead may dominate |
| LIT157-02 | Exploration-floor sampler with an explicit second-moment inflation budget | Rare/failed mutation families preserved in history | Reserve ε mass over identity-deduplicated candidates; record actual probabilities | Does not make unsupported rewards identifiable |
| LIT157-03 | Actionwise uncertainty-charged KL teacher tilt | M teacher information without online M deployment | Separate target arm using bound B and common F deployment | Unverified value-error radii give only a heuristic gate |
| LIT157-04 | Paired teacher delta with a calibrated control variate | Failed online M paired with successful offline signal | Use common roots/randomness, coefficient fitted only on calibration roots | Reusing test-fitted coefficient biases the reported contrast |
| LIT157-05 | Head-gradient coreset with logit-error budget | L4 Gram arithmetic and Q's explicit gradients | OMP/greedy subset, exact current mismatch, same serialized guard | Hidden updates invalidate stale gradient geometry |
| LIT157-06 | Distributed need×gain with a charged omitted-state tail | Mattar–Daw replay and causal memory | Sum touched states plus a tail bound; training-only occupancy | Single-state product is insufficient for a shared model update |
| LIT157-07 | Small interpretable VOI-mixture controller with explicit setup amortization | Negative short-session online memory runs | Fit only three simplex information features and a cost feature, train/test split by source family | A fitted VOI feature is not a valid information bound automatically |
| LIT157-08 | Root best/challenger evidence transport for a fixed teacher panel | Fresh live statistics and preserved uncertain outcomes | Interval propagation and query selection on an isolated fixed leaf oracle | Changing rollout policies and cached outputs do not create iid samples |
| LIT157-09 | Coupled-Gumbel scarce-budget teacher candidate with support identity | Existing low-budget MCTS teacher and prior policy | Same Gumbel vector for candidate set and selection, then common deployment | Exact-bandit guarantee does not certify noisy q estimates |
| LIT157-10 | Costed teacher/apprentice two-gap routing | M-teacher→F-deployment signal | Track expert improvement, imitation gap and total generation/fit/deployment cost separately | Lower imitation loss need not improve strength |

For LIT157-04, an unbiased control variate requires a known or independently estimated reference mean: `Y=X−β(Z−EZ)` with β fixed before the evaluated sample. Its variance is `Var X−2βCov(X,Z)+β²Var Z`, minimized at `β=Cov(X,Z)/Var Z` when Var Z>0. A finite estimated reference mean adds its own uncertainty and cost. This construction applies to estimating a paired teacher effect; it does not alter live visit counts.

## Integration decision and minimal actual experiment

Keep the preregistered F/M/G/P/PC/Q panel intact. Implement **PC** first and test whether it reproduces P's actual forward/gradient/model bytes. Next execute fresh M/F target generation and ordinary tiny-network fits, evaluating both models under the same F search. In parallel, add the cost-aware sampler as a separately identified reserve on a small head; its finite algebra has already been checked here and can be translated to Rust without a new linear-algebra dependency. Do not label its sampler as implemented or trained until the native consumer actually runs.

For all results, separate target quality, training loss, full CPU/wall time, deployment strength and incomplete outcomes. Unknown completions retain their signed finite-panel interval. A failed engine route retains its exact rule/protocol failure and cannot be replaced by a different game. The proposed mathematics supports constructive candidates; promotion requires measured behavior on the new source-bound panel.

## Produced intermediate evidence

`references.json`: ten primary sources, precise URLs, retrieval method and boundary.

`literature_cost_sampler_check.py` and `literature_cost_sampler_results.json`: reproducible finite scalar-allocation checks, independent from native Quartz execution.

This note does not claim publication novelty, all-history coverage, a trained model, empirical speedup or game-strength improvement.
