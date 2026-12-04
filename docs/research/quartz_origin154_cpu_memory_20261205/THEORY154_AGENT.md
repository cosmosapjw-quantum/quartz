# Quartz154: CPU stopping, priced exact memory, and decision-aware distillation

## 1. Authority, evidence, and intended implementation

This is an independent theory handoff for the authorized Origin154 cycle. The parent owns stage completion, publication, native implementation, and empirical decisions. The verified153 checkout was clean at `e32108111b7ae665b57efe041fb937d45e7a0d47`. Its final MathHarness SHA256 is `b8345e7b13ebc2cc2bec95cfd500e8ece004771254cf2981cfabbaa8c4af1569`; the resurrection registry SHA256 is `693a91eb8609d0525a7dccfabcd955accca72915a7ff9de98a6bb6bb2c36d202`. The read-only survey covered the registry's1,011 contextual records,791 retained distinct source payloads, and20 final153 candidates. `NOVELTY154_THEORY.json` records the bounded search.

The intended154 worktree is `/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_20261205`. No native, driver, or frozen153 files were edited by this theory task. All calculations here concern explicitly defined mathematical models. The proposed native CPU governor, learned query gate, and distillation loss must obtain their own implementation and experimental evidence.

Evidence labels: the propositions below are **derived**; the enumerated checks are **numerically checked using exact integer/rational arithmetic in a finite range**; quoted source implications are **literature-supported within the indicated scope**. Actual cost distributions, runtime-predictor coverage, finite-search Q accuracy, and playing advantage remain empirical questions.

Resource units are CPU seconds or integer CPU nanoseconds. A process CPU clock measures CPU consumed by its process, including all its threads; it does not measure another process's CPU. Wall seconds are a separate diagnostic. Root values and terminal utility are dimensionless in one declared root-player convention, preferably[-1,1]. Logits are dimensionless. Costs are not thermodynamic energies, and a CPU price is an accounting coefficient rather than physical temperature.

The concrete first implementation should have three routes:

1. A native process-CPU monitor at simulation boundaries, with measured initialization, quantum, tail, and actual overrun. A predictive reserve can avoid starting likely-unaffordable work while remaining visibly a forecast.
2. One small shared query gate, fitted from previous paired full-CPU differences, using features available before new search results. Every gate evaluation is charged, including bypasses.
3. A legal-class, alias-aware cost-sensitive hinge added to ordinary policy/value distillation. Root-action scores come from a separately frozen stronger reference; unvisited scores and their provenance remain explicit.

## 2. P1 — nonpreemptible CPU budget and the actual scope of a bound

LetB>0 be a request's CPU budget for one declared metered interval. LetC0≥0 be mandatory initialization already consumed before the first optional simulation. At a simulation boundary, c_k is the CPU elapsed in this interval, measured before starting the next indivisible quantum. Quantumd_k≥0 includes all work until the next boundary: ordinary tree operations, actual evaluator work, exact-memory lookup/journaling, and monitoring work assigned to this interval. LetF_N≥0 be finalization after the last boundary. All components have disjoint ownership.

First suppose clock readings are exact and the simple guard starts the next quantum only whilec_k<B. The algorithm also has a finite logical safety cap, so zero-cost quanta cannot cause an infinite loop. If every started quantum obeysd_k≤D and finalization obeysF_N≤F, then

\[
T_{\mathrm{metered}}\le\max(B,C_0)+D+F. \tag{P1.1}
\]

Proof: with no started quantum, T=C0+F_N≤max(B,C0)+F. Otherwise the last started quantum begins withc_{N-1}<B, and its completion plus finalization costs less thanB+D+F. A logical-cap exit earlier also satisfies this argument. A clock under-reading error bounded byη changes the bound to max(B+η,C0)+D+F. The maximum duration observed in one run can instantiate an **ex post descriptive bound**; it is not a certified upper bound for the next run.

A stronger guard starts work only if

\[
c_k+D+F\le B. \tag{P1.2}
\]

If initialization is feasibleC0+F≤B and D,F are genuine valid upper bounds, the final started quantum and finalization finish byB. A forecast quantile or observed maximum is not, by itself, such a bound. The correct output retains `budget_cpu_ns`, `meter_start_scope`, `initial_cpu_ns`, `completed_iterations`, `last/max_quantum_cpu_ns`, `tail_cpu_ns`, `total_native_process_cpu_ns`, and `overrun_cpu_ns=max(0,total_in_declared_scope−B)`.

The distinction between request scope and full experiment cost is algebraic. If process startup, JSON preparation, client feature extraction/inference, response serialization, exit work, or source-memory warmups lie outside the metered interval, then

\[
T_{\mathrm{all}}=T_{\mathrm{metered}}+T_{\mathrm{excluded}}.
\]

They must be measured in the full lifecycle ledger. P1.1 becomes an all-in bound only after adding an appropriate bound forT_excluded. A single native process clock cannot silently enforce a budget for a separate Python process. The154 experiment can compare equal requested CPU caps while reporting different realized all-in costs; equal caps alone do not establish equal costs.

The permitted mandatory work must be explicit. If the system requires one root evaluation before returning a search policy, a budget smaller than this work can be exceeded even with zero simulations. Another valid design returns a legal, explicitly labeled fallback without that evaluation. These have different contracts; a fallback must not be presented as an evaluated search result. Terminal states can retain153's zero-evaluator/no-model path while still reporting real parsing and process CPU when the ledger measures it.

**Code bridge.** Read one monotone process CPU source; record its exact interval. Guard before each simulation; account the atomic quantum; retain the independent logical cap; collect the final result before the final accounting sample or separately meter its tail. Do not sum nested lookup and journal diagnostic timers into already-inclusive process CPU.

**Literature relation.** Russell–Zilberstein distinguish interruptible and contract algorithms; Hansen–Zilberstein explicitly price monitoring; Baier–Winands study stopping between MCTS rollouts. P1.1–P1.2 are elementary operational bounds for this declared CPU interval, not a theorem transferred verbatim from those papers.[S1–S3]

## 3. P2 — risk-spent predictive reserves

LetF_k denote the history available before the decision to start optional quantumk. LetR_k≥0 be a predictable reserve for that quantum plus the tail that would be paid if stopping immediately afterward. LetI_k∈{0,1} be the predictable decision to start it. Suppose the predictor satisfies the **conditional** guarantee

\[
\Pr\{d_k+F_{k+1}>R_k\mid\mathcal F_k\}\le\alpha_k,
\qquad \alpha_0+\sum_k I_k\alpha_k\le\delta\quad\text{pathwise}. \tag{P2.1}
\]

The guard allowsI_k=1 only whenc_k+R_k≤B. Let E0 be the event that a zero-quantum return exceeds B through mandatory initialization and its tail. Require Pr(E0)<=alpha0 (alpha0=0 for a valid deterministic initial/tail guarantee). If no reservation fails, the final started quantum's inequality implies its result plus tail finishes byB. Thus, by a conditional union bound,

\[
\Pr\{T_{\mathrm{metered}}>B\}
\le \Pr(E_0)+\sum_k\mathbb E[I_k\mathbf1\{d_k+F_{k+1}>R_k\}]
\le\alpha_0+\mathbb E\!\sum_kI_k\alpha_k\le\delta. \tag{P2.2}
\]

No independence across quanta is needed once P2.1 is valid. Predictability and conditional coverage are the load-bearing assumptions. A calibration set's marginal95% quantile generally does not imply95% conditional coverage after an adaptive gate selects a particular family, state, or late-search prefix. A long-run conformal coverage statement is also not the same as P2.1. The154 governor can implement a useful forecast reserve without claiming P2.2; it should record residuals and realized overruns to determine whether stronger calibration is feasible.[S8]

An explicit model calculation gives a scale check. Suppose one residual quantum durationD is exponential with rateκ>0 in inverse CPU seconds, and remaining allowance isr≥0. Then

\[
\Pr(D>r)=e^{-\kappa r},\qquad
\mathbb E[(D-r)_+]=\frac{e^{-\kappa r}}\kappa.
\]

Choosingr=−log(α)/κ gives violation probabilityα and expected overrunα/κ. Wolfram independently evaluated both integrals, both substitutions, and the zero/infinite-reserve limits. This is a conditional distributional example, not an empirical model of Quartz runtimes. `WOLFRAM154.json` preserves the returned calculation.

**Code bridge.** A reserve object should distinguish `deterministic_upper_bound`, `conditional_probability_bound`, and `forecast_only`. The minimum viable154 implementation uses the third unless it has actual supporting calibration. Risk-spent reserves are a genuinely distinct prospective candidate from153's physical-call cap and epoch-hazard retention.

## 4. P3 — exact memory under a CPU stopping time

Assume identical initial state, typed history, deterministic evaluator bytes, ordered policy/action map, random tape, PUCT configuration, and zero imported search statistics. Exact memory changes only how an evaluator payload is obtained at the same ordinary demand location. Selection and backup must not inspect elapsed time except to decide whether another complete simulation starts.

LetX_n be the search-visible tree/statistics and random-tape state after logical simulationn; memory metadata, timing and physical-call counters are excluded. The153 induction gives

\[
X_n^F=X_n^L
\]

for eachn both executions complete. A CPU monitor returnsX^F_{N_F(B)} andX^L_{N_L(B)}. Therefore the valid comparison is common-prefix equality for0≤n≤min(N_F,N_L). No equality of final move, teacher, or model follows when the stopping indices differ.

A useful sufficient condition for greater logical work under the simple P1 guard is cumulative prefix-cost dominanceC_L(n)≤C_F(n) for alln and a common logical cap. Then the less expensive path cannot reachB in fewer completed quanta. A predictive reserve can itself differ across arms; in that case cumulative work-cost dominance alone is insufficient because the guard also depends on the forecast reserve. Either compare the full admission conditions or retain only the prefix theorem.

More completed simulations do not yield a pathwise quality theorem without a monotone-quality assumption. A finite counterexample suffices: both logical traces recommend `good` after simulation1 and `bad` after simulation2, with actual utilities1 and0. UnderB=2, fresh costs[2,2] and lazy costs[1,1], so fresh returns after one simulation and lazy after two. Prefix equality and lower cost coexist with worse returned utility. This example concerns the logical implication; it is not a claim that these exact values came from a native154 game.

**Code bridge.** Preserve the fixed-iteration F/L null control for payload/trace correctness. Treat CPU-governed output changes as a separate experimental mechanism. Compare completed work, actual CPU, action disagreement and utility; do not fail a correctly time-capped implementation merely because F/L end teachers differ. A time-sensitive feature that changes PUCT selection, rather than just stopping or exact retrieval, would require a new coupling argument.

**Literature relation.** Murray et al. show that real-time stopping can change distributions in MCMC/SMC when duration depends on the sample. Their stationary-law correction is specific to that setting and is not imported into MCTS. It supports checking the stopping mechanism; P3 is our direct finite-prefix derivation.[S4]

## 5. P4 — trained query routing with a paid decision cost

At feature vectorx, let paired reference costs beC_F andC_L and defineΔ=C_F−C_L in CPU seconds, including the declared complete native/client lifecycle of those alternatives. Letm(x)=E[Δ|x]. A learned rule usesd(x)=1{m_hat(x)>0}; the oracle choosesd*(x)=1{m(x)>0}. Pointwise,

\[
m(x)(d^*(x)-d(x))
=|m(x)|\mathbf1\{d^*\ne d\}
\le |m(x)-\widehat m(x)|. \tag{P4.1}
\]

When signs disagree, the prediction error must cross zero and hence be at least|m|; otherwise the left side is zero. Thus expected oracle routing loss is bounded by the corresponding mean absolute prediction error under the deployment distribution. This is a statement about a given error, not a certificate supplied by training loss.

Letg(x)≥0 be feature and inference CPU paid on every invocation of the gate, including bypass. Fresh-baseline net saving is

\[
\Pi=\mathbb E[d(x)m(x)-g(x)]. \tag{P4.2}
\]

The oracle gate benefit isE[max(m,0)−g], and P4.1 lower-bounds the trained rule by that benefit minusE|m−m_hat|. A positive routed-query conditional gain does not implyΠ>0. Example:10% of queries save10µs, all queries pay2µs, so total expected saving is−1µs/query. If the gate itself can be bypassed, that is a higher-level action with its own observable-feature cost, not a free exemption.

Training onlog(C_F/C_L) optimizes a different conditional estimand fromC_F−C_L. The root's proposed per-query label(C_F−C_L)/n_queries has an explicit average CPU-time unit and is suitable providedn_queries and the associated acquisition/warmup scope are preserved. Repeated timing windows for the same semantic query are repeated measurements, not newly independent states. Average them or group them before splitting.

The154 deployment uses different CPU-based stops and a fresh state panel, whereas153 L/F labels arose from fixed logical work. The source and target distributions/estimands differ. A small gate can still be learned from the old evidence and tested prospectively; P4.1 becomes an empirical guarantee only with a defensible error assessment on the actual target distribution. No signature of the later outcome, teacher scores, or elapsed saving may appear among pre-search features.

**Novelty relation.** The whole-pipeline paid gate is alreadyN151-16; conditional signed benefit isN153-C03. These are **resurrected mechanisms**, not new154 ideas. The concrete new work is fitting and measuring the tiny shared query gate with a prospective154 deployment contract. Its architecture and measured costs, rather than a new name, determine the scientific contribution.

## 6. P5 — alias-aware action-gap hinge and teacher-error transfer

### Typed actions and classes

LetA(s) be the nonempty finite set of legal typed actions at a nonterminal root. Letφ:A→I be the actual policy-index map, possibly many-to-one. Reference scoresq_hat_a use the same root-player sign for all actions. Define

\[
q^*=\max_{a\in A}\widehat q_a,\quad
v_i=\min_{a:\phi(a)=i}\widehat q_a,\quad
v^*=\max_{i\in I}v_i,\quad
\delta_{\rm alias}=q^*-v^*\ge0.
\]

LetJ*={i:v_i=v*} andz_i be the network's legal-class logits. Retain all tied best classes and putz*=max_{j∈J*}z_j. The excess hinge is

\[
h(z;\widehat q,\phi)
=\max_{i\in I}\{v^*-v_i+z_i-z^*\}. \tag{P5.1}
\]

It is nonnegative: a class achievingz* contributes zero. Letiθ be any argmax of the legal logits, and letaθ be any typed action withφ(aθ)=iθ. Then

\[
q^*-\widehat q_{a_\theta}
\le q^*-v_{i_\theta}
=\delta_{\rm alias}+v^*-v_{i_\theta}
\le\delta_{\rm alias}+h. \tag{P5.2}
\]

The last step usesz_iθ≥z*. It remains valid for every tied argmax and every typed decoder within its selected class. Root's proposed raw hinge

\[
L=\max_i\{q^*-v_i+z_i-z^*\}
\]

is exactlyδ_alias+h. It has infimumδ_alias over unconstrained logits: the lower bound follows fromh≥0, whilez_i=v_i−v* makes every term ofh zero. Training withh orL has the same gradient because the teacher-derived floor is constant. Loggingh andδ_alias separately prevents representational aliasing from being mislabeled as optimizer failure.

With multiple tied best classes, h need not be convex: it subtracts a maximum of best-class logits. No convex optimization or convergence theorem is asserted. The selected class is the raw-logit argmax; a multiplicity-corrected typed decoder requires effective logits z_i-log(m_i), where m_i is class multiplicity, for the analogous bound.154 reports raw-class proxy regret separately from actual native decisions.

The floor is irreducible for this **class-only guarantee uniformly over all typed decoders inside the class**. It is not an impossibility theorem for native MCTS, which can use typed states, fresh search statistics, and other scores to distinguish actions after reading the same policy-head index. A fixed typed decoder with extra information can have smaller actual regret than this worst-member bound.

### True-score error

Suppose there exist target one-step scoresq_a satisfying|q_hat_a−q_a|≤ε for every legal typed action. Then

\[
\max_a q_a-q_{a_\theta}
\le \max_a\widehat q_a-\widehat q_{a_\theta}+2\varepsilon
\le \delta_{\rm alias}+h+2\varepsilon. \tag{P5.3}
\]

This is the complete proof: maxq≤maxq_hat+ε andq_aθ≥q_hat_aθ−ε. No action-gap distribution assumption is required for this finite one-step inequality. A global policy-value or game-strength bound would require additional dynamic assumptions and is not obtained by repeatedly asserting P5.3.

With complete exact tactical/game scores, ε=0 can be certified for the corresponding action set and utility definition. Finite-searchQ values ordinarily have no supplied uniform error bound. Filling unvisited actions with the current root value produces a defined empirical target, not a valid certificate ofε. Such samples must retain typed-action coverage, N, the fill rule, best-class membership, the alias floor, reference source/model, budget, and actual cost.

### Computation and training contract

For a sample, freezeq_hat andφ; form each class's minimum by an exact legal typed-action grouping; computeclass_gap=v*−v andlegal logits. A direct tensor expression is

```python
best = class_qmin == class_qmin.max()
zbest = legal_logits[best].max()
hinge_excess = (class_gap + legal_logits - zbest).max()
loss = policy_ce + lambda_gap * hinge_excess + value_loss
```

All values/logits must be finite; terminal roots are handled separately. Invalid classes are excluded rather than assigned an invented reference value. Equality to an actually attained maximum gives a nonempty best set; a separately chosen near-tie tolerance changes the target construction and must be frozen. Root-player sign conversion occurs before forming class minima. Action serialization andφ identity must match the native model.

Freezeλ_gap and any score rescaling before the evaluation panel. Report ordinary CE/value loss, excess hinge, alias floor, root-action proxy regret, typed coverage, and actual downstream games separately. The theorem concerns greedy policy-head class selection. Native MCTS uses the head as a prior and can choose another action, so its playing effect remains an experiment.

**Literature relation.** Lazaric–Ghavamzadeh–Munos define action-value regret as the cost-sensitive policy-classification loss. Farahmand studies additional action-gap regularity that can improve policy-value error rates. Our typed-action quotient, class-min robust target, explicit alias floor and teacher-error transfer are the concrete154 application. We do not transfer their finite-sample/global policy theorem to neural PUCT.[S5,S6]

## 7. P6 — family-balanced shared-controller learning

ForF declared families and a genuinely shared parameter vectorθ, define

\[
J(\theta)=\frac1F\sum_{f=1}^F\mathbb E_{x\sim D_f}\ell(\theta;x).
\]

Equal-family sampling directly estimates this objective. If an adaptive sampler choosesfamilyf with a predictable positive probabilitys_f and then draws from the unchangedD_f, the estimatorg_f/(F s_f) is conditionally unbiased for∇J whenever the relevant gradients are integrable. The positivity floor controls extreme weights; it does not make correlated replay samples independent.

The153 cost-aware stratified gradient prototype can now be used for the shared query gate because its input is a fixed-size feature vector and its parameters really are common across games. Separate SmallNets with different policy heads are not automatically samples of one common gradient vector. Their family-averaged outcome metric is still well-defined, but that is a different statement.

For independent within-family batches with gradient varianceσ_f² and per-sample costc_f, minimizingΣ_fσ_f²/(F² n_f) subject toΣ_fc_fn_f≤C givesn_f proportional toσ_f/√c_f in the continuous relaxation. Minimum counts, discrete batches, setup costs, and zero variance require explicit handling. This is inheritedN151-19/N153-C09; it is not a new154 candidate. The practical improvement is to instantiate its assumptions for the small shared controller and preserve the family objective when sampling nonuniformly.

## 8. Candidate novelty, reuse, and decision

The source survey found no matching mechanism in the811 retained payload/final-candidate objects for the first four patterns below. This is bounded evidence about this canonical corpus, not global novelty. Adjacent mechanisms were read, not merely dismissed by a missing keyword.

| Candidate label for parent registry | Concrete154 delta | Closest existing record | Status |
|---|---|---|---|
| CPU quantum-and-tail governor | Metered CPU guard, indivisible work, explicit initialized/tail scope and bounded overrun | N153-R08 physical-forward count cap | derived; native implementation required |
| Conditionally risk-spent runtime reserve | α-budget across adaptively started quanta; separate forecast/conditional/deterministic classes | N153-C10 epoch-lifetime hazard is a different random variable and purpose | derived; forecasting coverage unresolved |
| Clock-stopped common-prefix control | Preserve exact logical prefix while isolating different stop indices and utility effects | N153-R03 fixed-logical coupling | derived; concrete CPU-control diagnostic |
| Typed-alias cost-sensitive hinge | Class-min action costs, robust decoder bound, alias floor and2ε transfer | N151-12 symmetry distillation and generic regret/archive candidates; no such hinge in checked corpus | derived and finite-check verified |
| Paid shared query-gate mutation | Train an actual small common controller from prior pairedCPU labels; charge bypass inference | N151-16, N153-C03 | explicit reuse/mutation; not counted as a new idea |
| Shared-parameter family sampling | Apply an existing stratified rule to an actually common gate parameter space | N151-19, N153-C09 | explicit reuse; new implementation rather than new theory |

Parent may assign R/C stage IDs; these labels do not preempt that registry. The four new constructions are different contracts, not four names for a universal performance theorem. The first, fourth, and gate mutation are the immediate code bridge. Conditional-risk calibration and deeper allocation remain bounded reserve candidates unless the cycle implements and evaluates them.

## 9. Actual checks and preserved limits

Command: `python theory_agent/theory_checks154.py` from a directory containing this artifact folder, or its absolute path. The script is stdlib-only and does not launch engines, fit networks, access remote files, or alter raw scientific inputs. Seed1540601 is fixed. It records input hashes before/after, Python version, output hashes, range, runtime, and command in `THEORY_CHECKS154_MANIFEST.json`.

The completed run checked52,488 integer simple-boundary cases;41,310 feasible strict-reserve cases;95,742 exact alias-hinge cases across52 legal-class maps;10,000 seeded rational perturbation cases; and1,681 exact gate-sign cases. All selected argmax ties and all typed members of each selected class were included. It also retained explicit underestimated-reserve, paid-bypass-tax, and CPU-stop utility counterexamples. Runtime was below one second on the observed local host. `THEORY_CHECKS154.json` contains exact counts rather than an implied exhaustive theorem domain.

Wolfram independently returnedTrue for the two exponential-tail integrals and their two reserve substitutions. The service's kernel version was not exposed, so it is not invented in the provenance. These computations support the accompanying direct proofs and examples. They do not validate native clock placement, the forecast's actual coverage, teacher accuracy, model gradients, or experimental performance; those are the subsequent coding/research obligations.

## 10. Primary-source record and interpretation

Sources were discovered through the selected Parallel connector, then the key passages were retrieved from primary publisher/author sources. Search session: `session_73a5e9ba25737674e11686725a2ac8b8`. The bounded research response is `resp_466b8a58-0a73-4255-b31a-6a9933268953`; it is a discovery/synthesis aid, not a substitute for source extraction. Exact extracted request IDs are in `SOURCES154_AGENT.json`. No unverified claim from the generated synthesis is adopted as a theorem.

- **[S1] Russell and Zilberstein, “Composing Real-Time Systems,” IJCAI1991.** [Primary proceedings](https://ijcai.org/proceedings/1991/0032.pdf). Distinguishes interruptible versus preallocated contract computation. This motivates our return/atomic-work contract; it does not specify Quartz's process CPU clock.
- **[S2] Hansen and Zilberstein, “Monitoring and control of anytime algorithms: A dynamic programming approach,” Artificial Intelligence126(2001),139–157.** [Author PDF](http://rbr.cs.umass.edu/shlomo/papers/HZaij01a.pdf). Prices monitoring and treats continuation/stopping as metalevel control. Its model assumptions and solution-quality information do not become certified neural-search quantities automatically.
- **[S3] Baier and Winands, “Time Management for Monte-Carlo Tree Search.”** [Author PDF](https://dke.maastrichtuniversity.nl/m.winands/documents/time_management_for_monte_carlo_tree_search.pdf). The exact retrieved version identifies itself as the corrected/revised2015-10-24 draft of the later IEEE TCIAIG article. It relates MCTS stopping and time management to move-selection rules. Its tested STOP/CLOSE mechanisms depend on most-visited readout; a speed estimate is not a worst-case runtime bound.
- **[S4] Lawrence M. Murray, Sumeetpal S. Singh and Anthony Lee, “Anytime Monte Carlo,” Data-Centric Engineering, published online2021-06-29.** [Published article](https://www.cambridge.org/core/journals/data-centric-engineering/article/anytime-monte-carlo/3E8ED0F13E0A1E3AF37D09E1515ABFA2). Studies duration-dependent stopping bias and a multiple-chain correction in MCMC/SMC. Only the stopping-dependence motivation is reused; no stationary-distribution result is applied to MCTS.
- **[S5] Lazaric, Ghavamzadeh and Munos, “Analysis of Classification-based Policy Iteration Algorithms,” JMLR17(2016),1–30.** [Published PDF](https://jmlr.org/papers/volume17/10-364/10-364.pdf). Definition1 uses greedy action-value difference as cost-sensitive policy loss. Its finite-sample policy-iteration analysis has policy-class, rollout, and distribution assumptions beyond our one-step inequality.
- **[S6] Farahmand, “Action-Gap Phenomenon in Reinforcement Learning,” NeurIPS2011.** [Published PDF](https://proceedings.neurips.cc/paper_files/paper/2011/file/013d407166ec4fa56eb1e1f8cbe183b9-Paper.pdf). Gives a mechanism by which sufficiently accurate action rankings yield good decisions and analyzes action-gap regularity. P5.3 is a direct finite-state bound, not an invocation of its global fast-rate theorem.
- **[S7] Sezener and Dayan, “Static and Dynamic Values of Computation in MCTS,” UAI2020, PMLR124,31–40.** [Proceedings](https://proceedings.mlr.press/v124/sezener20a.html). Formalizes computations by their effect on eventual action quality. The page authenticates the paper and abstract; its optimality theorem is not used here without separately verifying its detailed assumptions.
- **[S8] Angelopoulos, Candès and Tibshirani, “Conformal PID Control for Time Series Prediction,” NeurIPS2023.** [Published PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/47f2fad8c1111d07f83c91be7870f8db-Paper-Conference.pdf). Source search excerpts distinguish long-run coverage control from the stronger conditional per-step statement required by P2.1. No conditional runtime guarantee is attributed to this paper.

The proposed154 additions are known mathematical constructions or elementary corollaries adapted to a new code contract. We claim novelty only relative to the checked Quartz candidate corpus. No strong no-go or universal superiority result is asserted. The next step is to implement the bounded governor, the priced gate, and the alias-aware training variant, then evaluate the actual prospective data under frozen source/model/panel/resource identities.
