# Origin152: typed dormant search memory — R02–R05 construction

Status: THEORY CONSTRUCTION COMPLETE for the delegated R02–R05 scope. The propositions below are derived under stated assumptions; the arithmetic toys were checked directly in the tool runtime. No native implementation, learning run, game experiment, or independent R06 review was performed by this worker.

Date: 2026-12-04. Project base: 58a044e2588a81ae21e9c52a808b80a93ad117ea.
Authority read: project AGENTS.md and docs/research/quartz_origin152_adaptive_memory_20261204/P00.md.
Prior evidence read: Origin151 THEORY_DRAFT.md (relevant initial part), COST151_AUDIT.md, and LEARNING_CONTRACT151.md (relevant initial part). Parent/native survey supplied the additional integration facts that ArenaRef is non-owning and existing reservoir cooldown/Foundry hibernation are precedents. Those code facts are not claimed as this worker's direct source inspection.

## 1. Result and project-relative contribution

A useful first implementation is an owned, bounded snapshot of retired nodes and typed edges, with separate short- and long-retention stores controlled by a distinct metacontroller. A later request can rehydrate that structure into a fresh live arena, reuse a compatible evaluated expansion, or create an evaluator-specific branch and recompute only invalidated payloads. Its new live visit counts start at zero. Structural joins are admitted by semantic compatibility; empirical statistics require a separate evidence-lineage contract.

This preserves the user's proposal: early heuristic/budget pruning need not mean irreversible loss. It also preserves the separate GM/controller and MCTS roles. The MCTS selects game actions and expands the live graph; the controller selects retention, retrieval, revalidation, promotion, merging, and version branching under a resource budget. A transposition table answers whether currently encountered states coincide. Dormant memory controls what survives retirement and can become available again. The two mechanisms can share a typed key without becoming the same function.

The novelty claim is project-relative. Progressive unpruning, tree/graph reuse, node recycling, two-level search, adaptive replacement, and prioritized replay are published precedents [S01–S07,S11]. Parent-reported QUARTZ reservoir/hibernation mechanisms are additional local precedents. The proposed application is their concrete integration into an owned STM/LTM structural lifecycle with selective invalidation, real retrieval cost, and fresh-target accounting. No global invention or new asymptotic theorem is claimed.

Origin151 supplies a practical constraint: full-transfer median complete CPU ratios in Go13/19 ranged from 59.1439 to 148.0535, while the frozen route selected baseline in all 23 lane/model settings. This is evidence against unpriced full-root scans in those configurations, not evidence against bounded memory retrieval. The historical NN7 search advantage and its weaker teacher-learning result are separate estimands; this study must retain that separation.

## 2. R02: primary evidence and exact reuse boundaries

The companion SOURCES152.json records URLs, retrieval route, formula/section locations, assumptions, and adaptation limits. Primary texts were retrieved with Exa and Parallel; SciSpace independently located Mattar–Daw. Its automatic equation-extraction attempt returned insufficient context, so no formula claim rests on that extraction.

| ID | Primary source and verified location | What is reused | Boundary in Origin152 |
|---|---|---|---|
| S01 | Kocsis & Szepesvári (2006), *Bandit Based Monte-Carlo Planning*, §2.3–2.4, Theorems 3–6 | UCT distinguishes state/depth/action visits and relies on continued exploration; finite-horizon consistency has explicit reward/horizon assumptions. | It does not prove arbitrary PUCT, stale-statistics pooling, or an arbitrary resurrection schedule consistent. |
| S02 | Chaslot et al. (2008), *Progressive Strategies for MCTS*, §3.2–3.4 | Initially unavailable children can be progressively admitted. Mango's example admits k children after a parent-count threshold A B^(k-k_init). | This is a within-search unpruning strategy, not owned long-term storage; its empirical constants are not imported. |
| S03 | Czech, Korus & Kersting (2021), *Improving AlphaZero Using Monte-Carlo Graph Search*, graph data structure and backup sections; preprint §4.1–4.2, Eqs. (7)–(8) | Shared structural nodes need carefully separated edge/node value and visit semantics. | Merging a child node does not authorize adding its count to every incoming edge. Their step-key DAG construction is not a substitute for all game-rule history. |
| S04 | Hay, Russell, Tolpin & Shimony (2012), *Selecting Computations*, Definitions 1–3 and 6, Theorems 4–5 | Computations are metalevel actions, stopping yields max posterior expected utility, and computation has an explicit cost. | Cost is not inferred from NN calls. The paper's constant-cost Bayesian model is not a calibrated model of QUARTZ CPU time. |
| S05 | McClelland, McNaughton & O'Reilly (1995), *Why There Are Complementary Learning Systems…*, pp. 419–457, fast learning/interleaved consolidation discussion | Rapid episodic retention and slower integration supply a constructive architectural analogy. | Two caches do not establish a hippocampal mechanism or prove benefit. LTM may retain episodes without modifying NN weights. |
| S06 | Mattar & Daw (2018), *Prioritized memory access explains planning and hippocampal replay*, Methods §4.2, §4.2.1 Eq. (5), §4.2.2 Eq. (6), Fig. 1 | Expected decision gain and future need should jointly prioritize memory access. | Approximate Q values, opponent adaptation, multiple simultaneous policy changes, and real retrieval cost must be supplied by this project. |
| S07 | Megiddo & Modha (2003), *ARC*, algorithm in Fig. 4, §§III–IV | Recent/frequent resident records and ghost histories allow adaptive retention rather than a fixed split. | ARC studies demand paging with uniform pages. Variable-size capsules and unequal reconstruction cost require byte/cost accounting. |
| S08 | Silver et al. (2018), *A general reinforcement learning algorithm…*, main training description and Eq. (1), supplementary search methods | Search policies are generated from root visits, and policy/value learning has declared targets. | Search strength, current-search visit targets, game outcome targets, and transferred old statistics are different quantities. |
| S09 | Danihelka et al. (2022), *Policy improvement by planning with Gumbel*, §3.1 Eq. (6), §3.2 Example 1, §3.3 Eq. (7) | Low-budget root search can fail policy improvement when action coverage is poor; their deterministic-bandit construction has an exact improvement claim. | That theorem is not imported into an arbitrary memory-biased PUCT run. A revived candidate is not automatically a better teacher. |
| S10 | Seifert (2012), *Stochastic thermodynamics…*, §6.1 Eq. (110), §6.2.3 Eq. (128), §6.3, §12.2.2 | A controlled Markov model can quantify probability currents and path irreversibility. | The effective computation process is not thereby a physical heat engine. Local detailed balance, energy and temperature are not established here. |
| S11 | Rautureau, Cazenave & Piette (2026), *Generalized Rapid Action Value Estimation in Memory-Constrained Environments*, §§3.1–3.3 and §4 | GRAVE2, GRAVER and GRAVER2 combine two-level search, node recycling and forward AMAF sharing. | Their Go9/GRAVE evidence and MAST/AMAF statistics do not establish neural PUCT performance. Recycling and two-level retention are contemporary predecessors, not Origin152 inventions. |

S11's author PDF was directly read. It explicitly distinguishes permanently retained top-level information from discarded second-level trees, warns that recycled leaves may contain valuable AMAF information, and discusses expansion/recycling cycles. Its experiments are finite empirical evidence; failure to reject equal strength is not an equivalence theorem.

## 3. R03: objects, identities, pruning causes and contracts

### 3.1 Game, search and context

Consider a finite-horizon perfect-information game, or a discounted finite-state model with discount 0 <= gamma < 1. For finite-horizon analysis, append remaining horizon d to the state. For actual repeated games, append every rule-relevant history variable, such as repetition/ko history, side to move, clocks and special-move rights. The resulting semantic state is x. An initial state plus an ordered typed transcript is an admissible representation if replay reconstructs x exactly.

The rule implementation r supplies legal actions A_r(x), transition T_r(x,a), rewards, and native terminal results. A cutoff is not a rule terminal. Let theta identify encoder, model architecture/weights, output action transport, and deterministic evaluation convention. Let zeta identify return perspective, discount, horizon, rollout/backup convention, adjudication and other evidence-defining choices.

Three equivalence relations are needed:

- Structural compatibility: rules, complete state/history, action transport, real terminal semantics and transitions agree.
- Evaluation compatibility: structural compatibility plus the actual evaluator input/output function and relevant evaluation randomness agree.
- Statistical compatibility: the samples estimate the declared same return functional under an admitted sampling model, have known provenance, and are not double-counted.

A hash is an index into possible matches. Exact serialized equality or an admitted semantic equivalence check supplies the identity claim. A maintained incremental digest can keep lookup cheap, but its collision policy and actual equality check remain part of retrieval cost. Board-only identity is generally weaker than these relations.

Returns use a declared player perspective. In a two-player zero-sum game, transport from stored player p to target player q multiplies the return by chi(p,q), equal to +1 for the same player and -1 for the opponent. Do not assume that every edge toggles player when implementing this map. Structural transitions are often reusable across horizons; cutoff values, bounds and empirical estimates need their own horizon dependency.

### 3.2 Owned dormant capsule

A capsule is an owned finite object

C = (id, K_rule, K_state, K_eval, K_return, F, E, D, life).

F is a bounded rooted partial graph, not merely an action suggestion. Each retained node has an owned native state or an independently replayable typed history suffix with a valid base; each retained edge has a typed action, successor identity, reward/perspective transport, and expansion/terminal status. Frontier stubs explicitly mean unexpanded. Missing edges do not imply illegal actions. If only a subset of edges is retained, the capsule records that its legal-action enumeration is partial and preserves enough state to complete it.

E separates:

1. rule-derived terminal facts and certified bounds, each with proof/evidence scope;
2. evaluated expansion payloads, including unperturbed legal policy and leaf value;
3. historical sample records or aggregate summaries with exact lineage;
4. heuristic proposals, uncertainty estimates and retention scores.

D records transitive dependencies of each payload. life records retirement reason, originating root/search/sample IDs, creation and reuse age, bytes, observed costs, tier, compatible reuse count, and links to forks.

No live arena pointer, pending evaluation handle, virtual loss or thread ownership is serialized as usable live state. Root Dirichlet noise and transient tie state are not baked into a supposedly context-free policy cache. A revived expansion allocates new live objects and initializes live edge/node visits from zero unless a separately declared exact-resume mode is being tested.

A capsule must contain an actual node/edge reconstruction path. A policy-hint-only store is a useful alternative baseline but does not fulfill the structural-memory hypothesis.

### 3.3 Four retirement reasons

| Reason | Meaning | Permitted revival |
|---|---|---|
| Heuristic retirement | Current score/rank made the candidate unattractive. | Eligible when budget, uncertainty, relevance or model changes. It remains a legal possibility. |
| Budget retirement | Active memory or compute budget was exhausted. | Eligible after storage/retrieval pricing; preserve what was actually computed. |
| Scoped logical pruning | A valid bound proves exclusion for a specific rule/state/horizon/objective/window. | Reuse the proof only while dependencies and scope hold; a changed alpha/beta window may require reconsideration without invalidating the underlying bound. |
| Current-root unreachability | The executed move makes the branch unreachable from the present continuation. | It may still be useful in another episode or a semantically compatible future state; retention is a predicted-reuse decision. |

No-return permanence follows only from the exact scope of a logical fact or a deliberate retention budget. It does not follow from a low early heuristic rank.

## 4. R04: implementable controller and two retention timescales

The controller state is m_t = (STM_t, LTM_t, ghost_t, cost_t, context_t). Its actions are retain, ignore, retrieve, validate, rehydrate, merge, fork, promote, demote and evict. MCTS requests a candidate at an existing expansion/frontier event. Initially, retrieve at most a small predeclared number of capsules per event and cap nodes/edges/bytes in every capsule; do not scan all dormant roots or all legal actions on every simulation.

The smallest complete lifecycle is:

1. At a genuine heuristic/budget retirement, snapshot a bounded owned node/edge subgraph into STM.
2. On a later typed state request, use the key to retrieve candidate capsules.
3. Check state/rule/return compatibility and payload dependencies. Rehydrate compatible structure into the current arena.
4. For the same evaluator, reuse only an expansion payload known to equal what the fresh expansion would compute. For a changed evaluator, fork an evaluator-specific branch, retain compatible structure and rule-terminal evidence, and evaluate invalidated payloads within the ordinary current NN budget.
5. Set fresh live visits to zero. Let the actual current search select and back up the revived branch.
6. Promote after repeated compatible reuse with positive measured or calibrated net benefit, subject to the byte cap. Retain a bounded ghost record after eviction to observe missed reuse opportunities.

Exact structural merge is a union of compatible partial transition records, proved below. A conflict in rule context, history, horizon-dependent return or evaluator branch produces a typed fork; evidence from both sides is preserved with its identity. Recompute unresolved payloads instead of silently averaging them.

A practical two-speed payoff filter is

f_(t+1) = (1-alpha) f_t + alpha u_t,
l_(t+1) = (1-beta) l_t + beta u_t,   0 < beta < alpha <= 1,

where u_t is observed or explicitly estimated reuse payoff in one consistent unit. For a constant post-change payoff u, the exact transient is f_t-u = (1-alpha)^t(f_0-u), and analogously for l. Thus alpha=1/4 and beta=1/32 create request-scale decay times -1/log(3/4) and -1/log(31/32), approximately 3.48 and 31.50 requests. This is a concrete tracking design, not an appeal to a stochastic-approximation convergence theorem.

Promotion can require at least two distinct compatible reuse events plus positive conservative payoff; evaluator changes reset the relevant quality/evaluation-payoff component, not necessarily rule-structural reuse. A tier split can adapt from STM/LTM ghost-hit payoffs, as in ARC's general recency/frequency idea. Use byte caps or size classes; simply counting nodes across Go and chess can conceal a large memory difference.

Competing constructions retained for the experiment:

- Structure-only revival: restore typed nodes/edges and exact facts, reevaluate all model payloads; strongest version-robust baseline.
- Compatible expansion revival: additionally reuse same-evaluator policy/value expansions; expected best compute-saving path.
- Historical-evidence warm start: reuse statistical evidence only with the stronger lineage/estimand contract; defer activation until its distinct benefit is demonstrated.
- Hint-only memory: cheap comparison arm that cannot stand in for structural revival.

The R04 selected candidate is compatible expansion revival with structure-only fallback, STM/LTM ownership, fresh live visits, and strict caps. It may be implemented either as lazy first-touch replay for cold logical equivalence or as eager preexpanded warm search for a potentially useful changed search schedule. These modes have different acceptance claims and must be labeled. Historical empirical-count merging is not required for the first useful mechanism.

## 5. R05 proposition 1: exact expansion revival

Assume:

(a) the rehydrated state and fresh reference state are related by an action-preserving transition bisimulation, including relevant history, terminal rewards and remaining horizon;
(b) each restored expansion record equals the record a fresh expansion would produce under the current evaluator/encoder/action transport;
(c) root-only noise is generated in the same place, and stable action order, tie handling, stochastic evaluator keys and future random stream are coupled;
(d) both executions begin with identical fresh live search statistics and no pending virtual loss;
(e) both executions reveal expansions at the same logical first-touch boundary: a retrieved but not yet consumed expansion is treated as a cold unexpanded leaf, its cached value is returned on that first touch, and its descendants become traversable only when the cold reference would permit it. Equivalently, the expansion/leaf-consumption schedule is coupled explicitly.

Then replacing any finite sequence of fresh expansions by retrieval/revalidation/rehydration of compatible capsules preserves the corresponding sequence of logical search observations, selected actions and backed-up returns, up to the identity of allocated objects. Eagerly marking an entire restored subgraph expanded does not satisfy assumption (e). Physical NN calls and wall/CPU work can differ.

Proof. Initially the semantic state, action labels and live statistics agree. Suppose all prior logical search operations agree. Selection sees the same state, scores, ordering and coupled random choices, so selects corresponding actions. Assumption (e) makes the same node the next consumed leaf in both executions. If expansion occurs, (a) preserves successors and terminal observations; (b) supplies precisely the same evaluation record; (c) preserves noise and tie choices. Backup receives the same value in the same perspective and updates identical live statistics by (d). Induction over the finite operation trace proves the result.

A stale-evaluator capsule cannot satisfy (b) merely because its state matches. Its structure can still satisfy (a); recomputing invalidated payloads with the new evaluator restores (b) for the new branch. A nondeterministic evaluator with unmatched randomness may support distributional equivalence, but not pathwise identity.

Counterexample to omitting (e): let an already-expanded root have actions A and B with priors 0.9 and 0.1. A leads to a node whose evaluator value is +0.2 in root perspective and whose only child is terminal with root return -1. Use the illustrative root selection score Q(a)+P(a)*sqrt(N_root)/(1+N(a)), with one initial virtual root count so the first selection is A. A cold first simulation expands A and backs up +0.2. An eager zero-visit rehydration already marks A expanded, traverses its child, and backs up -1 instead. After this simulation N_root=2: cold A scores 0.2+0.9*sqrt(2)/2>0.1*sqrt(2), whereas eager A scores -1+0.9*sqrt(2)/2<0.1*sqrt(2). The second simulation therefore chooses A in the cold case and B in the eager case. After two simulations the root visit distributions are (1,0) and (1/2,1/2). Both reused payloads can be exact and all imported visit counters zero. First-touch replay fixes the cold-equivalence claim; useful eager warm search remains a separate admissible candidate whose policy difference and cost must be measured.

This proposition is an implementation-correctness target. It does not say that a retired branch must be selected, that the dormant-memory schedule matches continuously unpruned MCTS, or that a different finite-budget schedule is stronger. Its experimentally decisive version compares revived expansion against fresh reconstruction using identical logical search state.

## 6. Proposition 2: structural join and selective invalidation

For a fixed compatible structural context, represent a capsule's structure as a finite partial map

F : (state-key, typed-action) -> (successor-key, reward, real-terminal-payload).

Also retain explicit partial/completed expansion flags. Two maps are compatible if every overlapping key has the same semantic payload and compatible completion information. Define their join F join G as their union.

Then join is commutative, associative and idempotent on compatible maps, and is their least upper bound under inclusion of verified records. It preserves exactly the union of known transition facts, while leaving previously unknown edges unknown.

Proof. Compatible map union is well-defined. Ordinary set union is commutative, associative and idempotent. Every record in F or G belongs to the union; any map extending both contains every such record, proving leastness. Completion information is combined only when its legality-completeness claim remains valid, so unknown actions do not become false illegalities.

For each payload e, let Dep(e) contain its full transitive dependency set. For changed dependencies Delta, define I_Delta(E) = {e in E : Dep(e) intersect Delta is empty}. Then

I_Delta(E join E') = I_Delta(E) join I_Delta(E')

whenever the original join is compatible.

Proof. Membership on either side is exactly membership in at least one source and absence of a changed dependency. The union/filter identity is algebraic for a consistent per-payload predicate, even if its recorded dependencies are incomplete. Complete transitive dependencies are required for the semantic guarantee that every surviving payload remains valid.

Computational consequence: rule-state structures can survive a model update, model evaluations can be invalidated selectively, and composite bounds depending on those evaluations must also be invalidated. An exact game-terminal proof depending only on rule/state need not be discarded when weights change. A cutoff estimate cannot be relabeled a rule-terminal fact.

Conflict handling is constructive: split by the smallest changed typed context, preserve both archival branches, and reconstruct a new current branch. A contradictory successor for equal full structural identity is an implementation/provenance defect to resolve, not an opportunity to average transitions.

## 7. Proposition 3: evidence merge without duplicated visits

Let E_1 and E_2 be maps from sample IDs to return records under the declared compatible return convention. An ID includes enough lineage to identify the physical sample and its state/perspective occurrence. Repeated identical IDs must carry identical payloads. Define E = E_1 union E_2, not concatenation. Then

N(E) = |E|,
W(E) = sum_(i in E) z_i,
S2(E) = sum_(i in E) z_i^2.

If the ID sets are disjoint, these sufficient statistics add. In general subtract the intersection once. For N>0 the merged mean W/N is exactly the empirical mean over unique records; at N=0 keep N=W=S2=0 and an explicit no-estimate state.

Proof. Partition the union into E_1 minus E_2, E_2 minus E_1, and their intersection. Each unique ID contributes exactly once to each statistic. Disjointness removes the intersection term.

This is an algebraic identity, not an iid or confidence-bound theorem. MCTS return distributions can drift with the tree policy. Same evaluator identity alone does not prove a stationary common sampling distribution. A cross-policy aggregate may be an explicitly declared historical mixture, while remaining unsuitable for a current statistical bound.

Incoming-edge visit counts remain the number of actual traversals of that edge in the declared search. Sharing a child-state evidence pool never implies that all incoming edges were traversed. This is consistent with the distinction emphasized by graph-search predecessors [S03].

Smallest overlap counterexample: E_1={id1:+1}, E_2={id1:+1,id2:-1}. Correct union has N=2, W=0, mean 0. Naive addition gives N=3, W=1, mean 1/3. It both biases the estimate and overstates sample size. If two contexts map the same action to opposite return perspectives, even disjoint IDs cannot be pooled before the sign transformation.

First implementation consequence: retain old aggregates as archival evidence, but initialize new live visits at zero. This obtains structural/evaluation reuse without making sample-set bookkeeping a prerequisite for useful code.

## 8. Proposition 4: finite lifetime compute break-even

Fix a common semantic output contract and a common workload: the same sequence of requested expansions, with the same required payloads. Reuse and recomputation must produce equivalent evidence for those requests. Equal expansion payloads alone do not make two whole searches the same workload; that stronger coupling needs Proposition 1's first-touch/schedule condition. For one capsule over H candidate requests, let J be its compatible successful reuse events. Let c_write be admission CPU time, c_lookup,t include all hit/miss routing costs, c_redo,j the matched fresh-reconstruction CPU cost, and c_reuse,j the payload retrieval, validation and rehydration CPU cost, explicitly excluding the separately charged directory/index lookup. The timing intervals are disjoint; no lookup is debited twice. Let c_other>=0 include all otherwise unassigned maintenance, promotion, eviction and equality/index upkeep costs, with disjoint nonoverlapping accounting. Then the net lifetime CPU saving is exactly

Delta_cpu = sum_(j in J) (c_redo,j - c_reuse,j)
            - c_write - sum_(t=1)^H c_lookup,t - c_other.

This equality is cost accounting: partition the complete baseline and memory execution paths into common work and changed work, then cancel common work. It is positive precisely when avoided reconstruction exceeds all added lifecycle work. If c_redo is a counterfactual estimate rather than a paired measurement, the resulting Delta is predicted, not measured. For eager warm search with a changed request schedule, report each complete pipeline's actual cost and quality separately; the fixed-workload cancellation is not a claim of whole-search equivalence.

For homogeneous request probability p of compatible reuse, cost saving per hit s=c_redo-c_reuse, lookup l and admission w,

E[Delta_cpu] = H p s - H l - w - E[c_other].

When s>0, break-even is p > (H l+w+E[c_other])/(H s), for H>0. If s<=0, this particular pure compute-saving route has no positive compute saving; a separate decision-quality gain can still justify retrieval.

Illustrative checked toy with c_other=0, not QUARTZ timing: H=100 requests, w=50 microseconds, l=1 microsecond/request, c_redo=80 microseconds, c_reuse=15 microseconds. Break-even requires more than 2.3077 compatible hits, or expected hit probability greater than 2.3077%. Ten hits save 500 microseconds. With a 2-microsecond redo cost, each 15-microsecond retrieval instead loses 13 microseconds before admission/lookups. This explains why matching NN-call counts is insufficient.

Track resource costs as a vector (CPU seconds, wall seconds, resident bytes/byte-seconds, physical NN calls). Scalarization is optional:

cost = lambda_cpu C_cpu + lambda_wall C_wall + lambda_mem Integral bytes dt + lambda_NN C_NN,

where coefficients have explicit utility-per-resource units and overlapping terms are not double-counted. If lambda_NN only estimates CPU already measured in C_cpu, adding both is invalid. Admission, copying, equality checking, model branching, promotion and eviction belong to the complete cost.

A finite net-benefit score can rank retention:

U_i = sum_(future requests t) P(compatible need at t) * expected saving_(i,t)
      + expected decision utility_(i,t) - lifecycle cost_i,

with a byte constraint sum_i b_i <= B. These forecasts must be calibrated on one split and tested on another; an exact hit count in an evaluated run is descriptive rather than a population guarantee.

## 9. Proposition 5: admissible retirement and resurrection regret

Let epsilon_live>=0 and epsilon_retire>=0. Let Q(a) be the true root action value for a declared finite game/horizon/opponent/minimax target. Suppose valid simultaneous bounds L(a)<=Q(a)<=U(a) are available. At a nonterminal root let nonempty A_live and D_dorm be a partition of legal root actions. Suppose the live solver returns a_hat with

Q(a_hat) >= max_(a in A_live) Q(a) - epsilon_live.

If every dormant action satisfies

U(a) <= max_(b in A_live) L(b) + epsilon_retire,

then full-root simple regret is at most epsilon_live+epsilon_retire.

Proof. For every dormant a, Q(a)<=U(a)<=max_live L+epsilon_retire<=max_live Q+epsilon_retire. The same upper bound also holds for live actions. Subtract the live-solver lower bound for Q(a_hat).

A failed sufficient certificate requires additional work or an explicitly reported residual gap. That work may tighten dormant upper bounds, raise live lower bounds, or resurrect a dormant action; failure of this test alone proves neither actual regret nor necessary resurrection. This is a sufficient root-quality condition; heuristic neural scores are not certified intervals. If the finite budget ends before it is established, report the residual certified gap rather than converting an unknown branch to a loss.

A directly computable final certificate for any chosen action is

gap_cert = max_a U(a) - L(a_hat).

If intervals are confidence statements rather than deterministic proofs, their simultaneous coverage event and probability must be stated. The algebraic bound holds on that event.

Checked toy: active action A has [0.61,0.67], dormant B has [0.58,0.92]. The current choice A has certificate gap 0.92-0.61=0.31. Revival and exact evaluation giving Q(A)=0.64, Q(B)=0.83 selects B with zero root regret. Neither the initial intervals nor the numerical values are measurements from QUARTZ.

Minimal no-revisit counterexample: a deterministic one-step root has two legal actions A and B with rewards 0 and 1. An early unverified heuristic ranks A above B, then permanently removes B. Any number of further evaluations of A leaves regret 1. One later evaluation of B resolves the error. This demonstrates a local failure of permanent heuristic exclusion; it is not a universal performance guarantee for any resurrection schedule.

A separate elementary error bound is useful only when its premise is actually available: if |Q_hat(a)-Q(a)|<=epsilon for every legal root action and a_hat maximizes Q_hat over all those actions, then Q(a_star)-Q(a_hat)<=2 epsilon. Indeed, Q(a_star)<=Q_hat(a_star)+epsilon<=Q_hat(a_hat)+epsilon<=Q(a_hat)+2 epsilon. If only the live set has this guarantee, combine it with the dormant bound above to obtain 2 epsilon+epsilon_retire. Native neural predictions do not automatically satisfy an all-action uniform-error premise.

For eventual-search consistency, a sufficient reduction is that retirement affects only a finite prefix and, after some finite time, the algorithm is exactly an already consistent base search with finite inherited state and valid bounded initialization. A more general schedule needs an explicit fairness/convergence proof. Origin152 does not silently transfer UCT's Theorem 6 to arbitrary adaptive PUCT.

## 10. Proposition 6: exact need times gain under a fixed opponent model

For an MDP with bounded rewards and discount gamma<1, fix the environment transition model; in a two-player game this means fix the opponent policy. Let pi and pi' differ only at state s. Let Q^pi be the exact action value under pi and define the unnormalized discounted occupancy

d_(x0)^(pi')(s) = E_(pi')[sum_(t>=0) gamma^t 1{x_t=s} | x_0=x0].

Then

V^(pi')(x0)-V^pi(x0)
 = d_(x0)^(pi')(s) * sum_a [pi'(a|s)-pi(a|s)] Q^pi(s,a).

Proof. Define A^pi(x,a)=r(x,a)+gamma E[V^pi(x')]-V^pi(x). Along trajectories generated by pi', summing gamma^t A^pi(x_t,a_t) telescopes to V^(pi')(x0)-V^pi(x0), since the bounded discounted tail vanishes. Taking expectation and grouping by states gives sum_x d^(pi')(x) sum_a pi'(a|x) A^pi(x,a). At every x other than s, pi'=pi and the inner expectation is zero. At s, sum_a pi(a|s)Q^pi(s,a)=V^pi(s), yielding the displayed formula.

Finite-horizon gamma=1 has the same identity after time augmentation, with a finite sum and the matching terminal boundary term. The formula is a standard performance-difference construction adapted to retrieval, not a newly discovered identity. It makes the gain/need distinction in [S06] precise.

A dormant capsule matters when its retrieval changes a useful local decision and that state will be visited. High novelty without gain, or high gain at a state never visited, has zero benefit in this model. A practical score is estimated_need * estimated_gain minus actual retrieval cost. If multiple states' policies change, retain the sum over those states. If the opponent changes, exact minimax values are unavailable, or Q estimates are biased, the score becomes a hypothesis to calibrate rather than an exact playing-strength result.

Bayesian metalevel variant [S04]: with current accessible information F and uncertain action utilities Q_a, define V(F)=max_a E[Q_a|F]. For an additional observation Z, conditional Jensen gives E[V(F join sigma(Z))|F]>=V(F). Net value subtracts the full computation cost. This models accessible information under bounded computation; it does not claim the memory device creates information absent from the full physical state.

## 11. Proposition 7: exact teacher-target contamination by old counts

Let n>0 fresh root visits yield policy pi_f and let m>=0 imported old counts yield policy pi_old, using temperature 1 for this statement. If m=0, define pi_mix=pi_f and treat pi_old as an arbitrary unused distribution. If they are combined as ordinary visits, the resulting policy is

pi_mix = (n pi_f + m pi_old)/(n+m).

Therefore

TV(pi_mix,pi_f) = [m/(n+m)] TV(pi_old,pi_f).

Proof. Subtract pi_f, factor m/(n+m), and use TV(p,q)=(1/2)sum_a |p(a)-q(a)|.

For action values in [-1,1],

|sum_a (pi_mix(a)-pi_f(a))Q(a)| <= 2 TV(pi_mix,pi_f).

The factor 2 is attained by two actions with values +1 and -1 and opposite one-hot distributions. With n=16 fresh visits on the +1 action and m=64 imported counts on the -1 action, TV=0.8 and the mixed target's expected value is -0.6 instead of +1: a decrease of 1.6. This checked toy shows how a useful search mechanism can generate a poor or differently defined teacher if archived counts silently dominate.

For temperatures other than one the first equality changes because count exponentiation is nonlinear; do not reuse this formula unchanged. A deliberately warm-started teacher may use a different declared target, but must be evaluated as such.

First implementation contract: store fresh/current visits, historical unique-sample evidence, and certificate-selected targets as different fields. Construct the ordinary visit teacher from fresh visits only. Zero-fresh-visit cases need an explicit fallback target type; imported visits do not cure the absence by relabeling history as new simulation.

## 12. Information, control, game theory, and effective nonequilibrium process

The information layer asks what evidence survives and how its availability changes decisions. The control layer allocates finite memory and computation through a causal policy on observed context and costs. The game layer identifies the actual target: finite-search decision, fixed-opponent value, minimax bound, training risk, or post-training match result. These layers share variables but not automatic guarantees.

Let Z_t contain live/dormant topology, capsule ages, model/rule context, measured payoff estimates and remaining resource budget. An effective controlled transition kernel P_theta(Z_(t+1)|Z_t,u_t) is a legitimate modeling object. Modes active, STM, LTM and invalid can be useful observables, but their coarse process need not be Markov unless omitted age/history information is negligible or explicitly retained.

Under an adopted continuous-time Markov approximation, with probabilities p_i and rates w_ij in inverse seconds, currents are J_ij=p_i w_ij-p_j w_ji. With positive reverse fluxes, an effective irreversibility rate can be defined by

sigma_eff = (1/2) sum_(i,j) J_ij log[(p_i w_ij)/(p_j w_ji)] >= 0.

Nonnegativity follows termwise from (x-y)log(x/y)>=0. Units are inverse seconds. The corresponding mathematical expression appears in [S10], Eq. (128). Multiplying by k_B provides entropy-per-unit-time units (J K^-1 s^-1) but does not establish physical entropy production for this software process. CPU joules, bath temperature and local detailed balance have not been identified. One-way observed transitions may make this expression infinite or unidentifiable; do not add fictitious reverse events merely to get a finite number.

Useful observables are directly measurable: transition counts between tiers; age-dependent reuse probability; bytes per useful revived edge; stale-payload fraction; repeated retire–revive cycles per useful expansion; NN evaluations avoided; and complete CPU cost. Excessive churn reveals a controller defect even without a thermodynamic interpretation. Time-varying evaluator and workload distributions naturally produce a driven, nonstationary effective process; they do not justify a claim of equilibrium or guaranteed optimization by entropy production.

## 13. Computational handoff and positive completion boundary

Required observable path for the first structural experiment:

retirement event -> owned capsule -> removal from active graph -> later independent request -> compatibility decision -> new live allocation -> revived typed edge actually selected -> current backup -> fresh teacher target.

A hit counter or hint callback alone does not establish this path. Conversely, structural revival can be scientifically useful even before any playing-strength gain is observed, if it preserves meaning and saves measured cost.

Minimum discriminating contrasts to hand off after R10:

1. No-memory baseline with the same native search/evaluator.
2. Bounded structure-only STM.
3. STM/LTM compatible expansion revival.
4. Optional hint-only comparator to isolate structural value.

Cost-matched and logical-search-matched comparisons answer different questions. The proposition-1 check couples logical operations to test semantic reuse; the practical comparison holds total CPU/wall/NN budgets as predeclared and tests decision quality and post-learning play. Do not count three timing repeats as three independent states, and do not equate identical color-swapped transcripts with independent games.

Concrete obligations for C stages and R06/R07, not executed here:

- Exact state/history roundtrip, action/terminal equality, and fresh-vs-revived expansion comparison.
- Same-state/different-evaluator branch, same-board/different-history rejection, return-perspective conversion, partial-expansion correctness.
- Structural merge idempotence and no borrowed arena-pointer lifetime.
- No imported visits in fresh targets; actual traversal of a restored edge.
- Bounded byte residence and lifecycle counters; complete CPU accounting including lookup, copying, validation, promotion and invalidation.
- Fixed train/calibration/test lineage; test dormant-need frequency before assuming useful LTM recurrence.
- Actual small-NN learning and matches separately from search wins, following the parent's full-cycle contract.

Claim ledger: propositions 1–7 are DERIVED conditional statements; numerical toys are NUMERICALLY CHECKED in the function runtime; published mechanisms are LITERATURE-SUPPORTED; the selected lifecycle is a PROJECT APPLICATION; lower total cost and stronger post-training play are CONJECTURAL until measured. Native correctness and performance are NOT_RUN by this worker.

## 14. Local derivation mapping and skill context

This section is this worker's stage-local mapping, not the canonical N152 candidate registry. The parent maps it to the history worker's canonical candidate IDs.

R02 application: map each prior source to a capsule payload or cost term with an explicit reuse boundary.
R03 application: use typed structural/evaluation/statistical compatibility and payload dependency filters to select merge, revalidate or fork.
R04 application: bounded owned STM/LTM revival broker with two-speed net-payoff tracking and ghost reuse observations.
R05 application: use exact revival, structural join, cost break-even, certified dormant gaps and target-contamination identities as executable acceptance quantities.

Skill context actually used: PhysMath Research Loop 1.3.0 SKILL.md; references/POLICY_INTEGRATION.md; THEORY_LOOP.md selected R02–R05; SUBAGENT_MODE.md, all from skill://plugins_6acdfbba921881919e0c17843706aef4/physmath-research-loop. Exa Search SKILL.md and references/searching.md; Parallel parallel-web-search SKILL.md. This worker constructed the requested theory, retained the original mechanism, respected the R02–R05 boundary, and did not perform an added review-of-review or start code/training/games. All canonical integration and admission remain parent-owned.

## Parent integration conditions (part of the statements under review)
For Proposition4, paired reconstruction costs hold the expansion workload/output contract fixed; c_reuse excludes the lookup term that is charged separately over every request. If complete searches choose different work, report their directly measured total difference instead of using the cancellation as an isolated causal saving.
For Proposition5, epsilon_live and epsilon_retire are nonnegative. The sufficient bound does not establish interval soundness for an NN heuristic.
For Proposition1, condition(e) is mandatory for trace equivalence. The selected eager native restoration only targets structural/evaluation validity and fresh counters unless the logical first-touch condition is separately implemented.
Canonical stage candidate IDs and priorities are in MUTATIONS152.json; the worker's section14 is a construction map, not a second stage registry.
Additional conditional retention/control derivations are in RETENTION_LAWS152.md. Native implementation and empirical performance remain unverified at this checkpoint.
