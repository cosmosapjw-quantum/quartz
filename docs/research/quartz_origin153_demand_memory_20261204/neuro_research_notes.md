# Quartz adaptive memory: primary-source research and implementation candidates

Research date: 2026-12-04 (Asia/Seoul). This is an intermediate research note for incorporation into the Quartz repository by the parent agent. Initially written before repository inspection; section 8 records a subsequent read-only comparison against all 20 Origin152 candidate entries and the first 350 lines of `src/mcts/memory152.rs`. No Quartz repository files were changed by this workstream. “Unused in all Quartz history” is not asserted: full-corpus novelty must be checked by the parent. Literature findings, derived contracts, and exploratory adapters are distinguished below.

## 1. Verified identity of the Sakana models

**CTM = Continuous Thought Machine.** The official announcement is dated 12 May 2025. Darlow, Regan, Risi, Seely, and Jones describe neuron-level temporal models and synchronization as a learned representation. Each neuron has its own small temporal function applied to a sliding history; selected pairwise activation correlations provide output and attention features. The model has an internal computational time axis. It is not intrinsically a spiking neural network, and the official paper's demonstrations do not establish MCTS strength gains.

Sources: https://sakana.ai/ctm/ ; https://arxiv.org/abs/2505.05522 ; https://pub.sakana.ai/ctm/ ; https://github.com/SakanaAI/continuous-thought-machines . Source reference opened here: `turn499530695view2` (project page). The announcement date was confirmed through Exa's official-page result.

**CMM = Continuous Memory Machine; paper title Continuous Memory Machines.** This is a real Sakana model, not a guessed expansion of the abbreviation. The arXiv record identifies Ciaran Regan, Kai Arulkumaran, Luke Darlow, Stefania Druga, Sebastian Risi, and Llion Jones; version 1 was submitted on 6 October 2026. The record states NeurIPS 2026 PALM Workshop. The STM is a rolling matrix A of neuron preactivations, and LTM is a persistent token matrix B. A Transformer jointly processes a sink token, B, and A. Transformed STM is used by neuron-level functions and then discarded; original A remains the sliding preactivation record, while transformed B persists.

Sources: https://arxiv.org/abs/2610.07907 ; https://arxiv.org/html/2610.07907 ; https://pub.sakana.ai/cmm/ ; https://github.com/SakanaAI/continuous-memory-machines . Opened references: `turn499530695view1` (arXiv record), `turn499530695view0` / `turn684862301view0` (official project). SciSpace independently located the exact paper with id `continuous-memory-machines-xziaxiffstcp`, but its extracted author ordering was incomplete, so the arXiv record is authoritative.

**Plastic CTM.** The official Sakana page connects this architecture to *Differentiable Plastic Recurrent Neural Networks: A Systematic Evaluation*, Regan, Arulkumaran, Risi, and Jones, TMLR 2026. Official paper URL: https://openreview.net/forum?id=8z0trg6tku . The direct OpenReview fetch encountered a browser-verification page; venue, title and formulas are independently available on the official Sakana page and code README. Code: https://github.com/SakanaAI/plastic-rnns . Opened repository reference: `turn823782443view4`.

In the official equations, with elementwise learned decay R and neural activation z,

\[
\widetilde P_{t+1}=\exp(-R)\odot\widetilde P_t+z_{t+1}z_{t+1}^{\mathsf T},\qquad
P_t=\beta\frac{\lVert W\rVert_F}{\lVert\widetilde P_t\rVert_F}\widetilde P_t,
\]
\[
G_t=\frac{W+P_t}{\lVert W+P_t\rVert_F},\qquad
a_t=G_tW_{\rm down}[z_t;o_t].
\]

The learned slow parameters remain fixed within an inference episode; fast weights change with activity. A zero-norm branch is needed in numerical code. The official study stresses causal interventions on plasticity: some nominally plastic baselines solve some tasks while plasticity is disabled. A Quartz adapter therefore needs frozen/zeroed/shuffled-memory controls, not just an architecture label.

## 2. Primary-source basis for cognitive mechanisms

1. Mattar and Daw, *Prioritized memory access explains planning and hippocampal replay*, Nature Neuroscience (22 October 2018), https://www.nature.com/articles/s41593-018-0232-z . Parallel returned the original abstract and discussion of need and gain. Direct search-service access failed, so use the original URL or retrieve through Parallel. Normative replay utility trades the future relevance of a state against improvement to its decisions. Exact decomposition and policy assumptions must be retained when borrowing its formula.
2. McClelland, McNaughton and O'Reilly, *Why There Are Complementary Learning Systems in the Hippocampus and Neocortex*, Psychological Review 102(3), 419–457 (1995). Author-hosted primary PDF: https://web.stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf . Fast episodic acquisition and gradual interleaved learning have different computational roles. This motivates a fast archive plus slow metacontroller training, not a claim that arbitrary search-node caches reproduce hippocampal physiology.
3. Benna and Fusi, *Computational principles of synaptic memory consolidation*, Nature Neuroscience (3 October 2016), https://www.nature.com/articles/nn.4401 . Coupled processes with multiple timescales protect memory against overwriting. Original abstract retrieved through Parallel.
4. Kaplanis, Shanahan and Clopath, *Continual Reinforcement Learning with Complex Synapses*, ICML/PMLR 80, 2497–2506 (2018), https://proceedings.mlr.press/v80/kaplanis18a.html . Primary page and abstract opened as `turn823782443view1`. Multitimescale synapses were implemented in tabular and deep RL to mitigate forgetting.
5. Bellec et al., *A solution to the learning dilemma for recurrent networks of spiking neurons*, Nature Communications 11, 3625 (17 July 2020), https://www.nature.com/articles/s41467-020-17236-y . Original article retrieved through Parallel; direct search-service open failed. Eligibility propagation combines local eligibility traces with learning signals. Using a scalar event trace in a metacontroller is an explicitly reduced analogue, not a reproduction of e-prop.
6. Miconi, Stanley and Clune, *Differentiable plasticity: training plastic neural networks with backpropagation*, ICML/PMLR 80, 3559–3568 (2018), https://proceedings.mlr.press/v80/miconi18a.html ; https://arxiv.org/html/1804.02464v3 . The full effective connection is fixed weight plus learned coefficient times a within-episode Hebbian trace; traces reset at episode boundaries, while slow parameters persist across episodes. The same source gives Hebbian and Oja updates.

These papers support mechanisms and mathematical constructions. Their reported benchmark gains are not Quartz or MCTS results.

## 3. Search-memory representation contract

Keep two roles explicit:

- **Evidence identity:** an exact state/transposition key, legal rules, player perspective, history-dependent legality, evaluator identity, target horizon and evidence provenance. Exact evaluator values may be reused under unchanged semantics. Backed-up search values require policy/target compatibility or revalidation. Sample identifiers and counts cannot be minted by recalling the same evidence twice.
- **Recall controller:** learned or heuristic representation used to select archived nodes for fresh work. Approximate similarity, fast weights, synchronization and learned memory are valid routing signals, but they do not establish game-state equality.

The active tree, transposition table and dormant-node archive can coexist. TT lookup shares exact reusable computation. Dormant-node recall restores a promising continuation when context or budget changes. A branch can share a verified state payload while keeping separate parent-edge statistics. Merge only evidence with compatible semantics and deduplicated observation identities; otherwise branch with provenance.

For sequential perfect-information games, preserve repetition/ko/rule counters in the identity. For imperfect-information or stochastic games, information-state or belief-state identity and chance sampling need additional contracts. Do not treat a board-only hash as universally sufficient.

## 4. Ten candidate adapters for mutation search

Each is an exploratory Quartz adapter, not an asserted literature theorem. “New” means new to this note until repository history proves otherwise. All cost formulas exclude the common evaluator cost. Let d be controller feature width, K the archived candidate count, p selected feature pairs, L the number of memory time constants, and m the combined STM/LTM token count.

| ID | Mechanism and computational form | MCTS connection | Cost and falsifiable prediction | Salvage of a failed predecessor |
|---|---|---|---|---|
| N01 | **Need × gain recall.** Score r_i = p_need(i) g_i - lambda c_i, with gain estimated from held-out continuation improvement and cost measured in time. | Reopen only nodes whose predicted benefit clears a cost threshold; a hard cap controls work. | O(K d), or O(k d) after indexed top-k retrieval. Prediction: higher useful-recall fraction and lower cost per rescued tactical error than LRU/FIFO at equal total time. | Retain a failed value-of-computation estimator as a ranking feature calibrated on actual correction events, rather than a hard pruning rule. |
| N02 | **CMM dual-store read/write.** [B', A_tilde] = attention([sink; B; A]); use A_tilde only for controller decision, persist B'. | STM records recent search surprises and disagreement; LTM holds compressed episode/candidate summaries. Include an explicit no-recall action (sink). | Full attention O(m^2 d); a tiny 2–8-token version or top-k cross-attention is a viable first implementation. Prediction: benefit at delayed revisitation; no-recall fraction rises on tasks without recurrence. | Keep failed memory embeddings for retrieval, remove their direct control over backed-up Q. |
| N03 | **CTM sparse synchronization.** For p selected pairs, S_ij <- rho_ij S_ij + z_i z_j; normalize by D_ij <- rho_ij D_ij + 1 if comparing across ages. | Features combine uncertainty, outcome surprise, opponent threat, branching and time pressure over internal search ticks. | O(p) updates and state. Prediction: time-permuting the feature history damages genuine temporal-controller gains, while instantaneous-statistic baselines remain unchanged. | Reuse failed covariance/entropy features as low-cost temporal interaction terms. |
| N04 | **Plastic fast-weight router.** P <- rho P + z z^T; P_scaled = beta ||W|| P / max(||P||, eps); route with W+P_scaled. | Within-game adaptation changes which memory entries receive work, while both contestants use the same frozen base evaluator. | Dense O(d^2), diagonal or sparse O(p). Prediction: freeze/zero/plastic-memory shuffle removes a portion of recall gain if plasticity is causally used. | Preserve successful slow controller weights; relearn only plastic coefficients and decay after a failed adaptive-policy run. |
| N05 | **Event-driven eligibility traces.** e_i(t) = exp(-(t-t_last)/tau)e_i(t_last) + event_i; delta w_i = eta delta_result e_i. | Surprise or an overturned root decision emits events; only touched archive/controller features update. This is SNN/e-prop inspired, not a spiking evaluator. | O(number of active events), with lazy decay. Prediction: fewer controller operations at matched search decisions; delayed corrections are assigned to recalled features more accurately than immediate updates. | Reuse a failed dense recurrent controller's features in an event-driven sparse trace. |
| N06 | **Multitimescale retention.** M_l <- rho_l M_l + (1-rho_l) z for log-spaced tau_l, optionally coupled by conservative exchange. | Fast trace detects current tactical drift; slow trace protects recurring strategic contexts. | O(Ld); choose L=3–5 initially. Prediction: lower forgetting after alternating game/task blocks than single-tau memory, without raising wrong-context recalls. | Recover a failed EMA memory by splitting its timescale rather than raising capacity alone. |
| N07 | **Complementary-learning distillation.** Train slow f_theta on a mixture of fresh corrected episodes and stratified older episodes, with memory retrieval as a feature or teacher signal. | Archive generates training examples of corrected actions; a small network learns when recall is useful. Keep the original evaluator baseline and equal initialization/steps. | Offline bounded minibatches; online O(dh). Prediction: lower held-out correction loss or better matched-budget games after real training; both memory cost and data generation cost recorded. | A failed search candidate may still produce informative disagreement/correction labels; reuse those without treating its whole policy as a teacher. |
| N08 | **Successor-need propagation.** Estimate discounted future occupancy n_i using an episode transition graph, n = sum_t gamma^t P^t q; approximate by sparse forward propagation. | Prioritize archive entries that become reachable after the current root shift and reverse-propagate newly important information. | O(E) per sparse sweep; bounded sweeps. Prediction: better recall after transpositions or root changes than recency-only memory; shuffle graph links as an ablation. | Reuse failed graph centrality as one candidate relevance feature, replace unrestricted centrality by state-conditioned occupancy. |
| N09 | **Context split with bounded staleness.** If evaluator/context change test exceeds threshold, create a child memory context; old payload remains searchable but prior evidence is revalidated. | Implements branching when an archived idea becomes relevant under a changed evaluator or opponent pattern. Shared immutable state payload reduces storage. | O(d) drift statistic plus lookup. Prediction: fewer harmful recalls than unconditional merge under evaluator-version or rule-context shifts. | Preserve old candidate structure but reset incompatible confidence/count evidence; failure identifies a boundary of reuse. |
| N10 | **Need-driven consolidation and bypass.** Memory capacity allocation solves approximate knapsack max sum_i p_i g_i x_i subject to sum_i bytes_i x_i <= B; reserve a diversity quota across games/context bins. | Consolidate reusable branch summaries, preserve rare corrected failures, and skip recall when estimated marginal value is below measured cost. | Sort O(K log K) infrequently; O(1) hot-loop admission thereafter. Prediction: useful coverage per byte improves; rare-game recall is maintained under mixed-game workloads. | A failed all-history archive contributes its best individually validated states; retain provenance while compressing duplicated payloads. |

Candidate N09 is a direct algorithmic proposal rather than a named neuroscientific result. N10 combines normative replay and resource allocation; its knapsack mapping is a direct construction. The parent should count these as candidates, not as implemented results until code and outputs exist.

## 5. Derived checks usable by the coding loop

### 5.1 Exact recurrence and complexity of synchronization

For fixed 0 <= rho < 1 and x_t = z_i(t)z_j(t), define S_t = sum_{u=1}^t rho^(t-u) x_u. Separating the u=t term gives S_t = rho S_(t-1) + x_t exactly. Likewise D_t = rho D_(t-1) + 1, so S_t / D_t is the normalized weighted correlation. Thus p selected pairs need O(p) state and arithmetic per tick; the full history O(tp) need not be stored. Distinct rho_ij and normalization states can be maintained per pair. This is an algebraic identity, not a guarantee of stronger play.

### 5.2 Recall admission with imperfect utility estimates

Let Delta_i be the true expected improvement in the specified decision objective from recalling node i, and c_i its true marginal cost in the same utility units. Suppose valid lower/upper bounds L_i <= Delta_i and c_i <= U_i are available. Admission L_i > U_i yields positive net expected utility Delta_i-c_i > 0 by subtraction. If instead point estimates satisfy |Delta_i-hatDelta_i| <= eps_D and |c_i-hatc_i| <= eps_c, the sufficient rule is hatDelta_i-hatc_i > eps_D+eps_c. Assumptions about these bounds must be verified or declared modeled. Empirical calibration with a confidence interval can support a probabilistic decision, not a deterministic performance guarantee.

For throughput alone, if archive upkeep costs u per decision, a successful lookup costs r, reconstruction costs b, and useful cache-hit probability is p, expected saved time is p(b-r)-u. A positive saving requires p > u/(b-r), when b>r. A replay/lookup that changes the policy needs a strength comparison in addition to this timing equation.

### 5.3 Finite discounted evidence is not fresh sampling

For independent observations with exponentially decayed weights w_j=rho^j, effective sample size equals (sum_j w_j)^2 / sum_j w_j^2. At infinite horizon this becomes (1+rho)/(1-rho), which stays finite for fixed rho<1. Recalling one archived observation repeatedly does not create independent observations and cannot increase this count. Confidence measures must be based on deduplicated underlying samples or a dependence-aware bound. This is especially important when memory merge and tree-backup statistics coexist.

### 5.4 Identity-preserving evidence union

Let E_A and E_B be evidence-ID sets with compatible value semantics. The merged sufficient statistics must be computed over E_A union E_B, not by summing counts unless E_A intersection E_B is empty. The exact correction is n_union = n_A+n_B-n_intersection and W_union = W_A+W_B-W_intersection. If intersection summaries cannot be recovered, use disjoint partitions or preserve separate statistics. A learned embedding match is never evidence of disjointness or state equality.

## 6. Minimal discriminating experimental design

The experiment should isolate two distinct outcomes: whether the memory metacontroller improves search, and whether its generated experience improves actual neural training.

For search, compare no-memory MCTS, exact TT-only MCTS, archive with FIFO/LRU recall, need-gain recall, then one neuro-derived component at a time. Use the same evaluator checkpoint, legal move rules and initial states. Report equal completed-evaluation budget and equal wall time separately, because an overhead-heavy memory can win under the first and lose under the second. Measure decision error/regret against available exact or stronger references, useful recall count, false recall count, controller time, evaluator calls, peak archive bytes and complete games where feasible.

For neural training, use identical small network initializations, optimizer, steps and per-game input conventions. Use disjoint trajectory/position sets and fixed validation seeds. A baseline branch trains on baseline-produced targets; a memory branch trains on memory-produced targets with equal data size and separately reported generation cost. Include a replay-content shuffle and a frozen-memory control. The most meaningful positive effect is held-out objective improvement and/or matched-evaluator playing performance, supported across seeds; lower training loss alone cannot establish better policy learning.

For heterogeneity, execute every actually available compatible engine/model discovered by the parent and enumerate those discovery results. Do not represent a small synthetic board adapter as a run of an uninstalled engine. Preserve per-game rows rather than hiding weak games in a macro average. Include game identity in evidence keys, feature masks and the training split; test leave-one-game-out routing when feasible.

## 7. Retrieval and provenance notes

- Exa searched 8 + 6 returned source slots (14 slots, not necessarily 14 unique pages) and fetched the official CMM page and repository.
- Parallel performed two batched searches for normative replay/consolidation and eligibility/plasticity originals.
- SciSpace located CMM and several similarly named but unrelated CTM papers. Those similarly named works were excluded from Sakana attribution.
- Official project/code evidence is sufficient for architecture description; numeric benchmark tables were not reproduced here.
- Direct OpenReview and some Nature URLs were inaccessible in the search-service fetch. Alternate Exa/Parallel excerpts were available; no browser sign-in or access-control workaround was used.
- The parent can open the explicit primary URLs before using web citation refs in the root answer. The strongest low-friction citations are arXiv CMM, official Sakana CTM/CMM pages, the Plastic-RNN repository, and PMLR primary proceedings pages.

## 8. Origin152 comparison and concrete Origin153 deltas

Read-only evidence: device `edd1b263-56a0-4391-8a2a-677dd00eabf5`, file `/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_20261204/docs/research/quartz_origin152_adaptive_memory_20261204/MUTATIONS152.json`, all 853 lines; and `/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_20261204/src/mcts/memory152.rs`, first 350 lines. The catalog names reference commit `58a044e2588a81ae21e9c52a808b80a93ad117ea`; that is its recorded baseline, not a newly verified HEAD for the mutable file read. Root owns exact final identity capture.

Origin152 already includes typed owned dormant expansions, fresh empirical counters, exact/history/evaluator matching, stale evaluator revalidation, merging/branching rules, complementary proof packets, byte accounting, same-state target correction, randomized omitted-node audits, and broad retention Bellman/resource objectives. The Rust implementation already has two decay timescales, with `fast = .75*fast + .25*payoff` and `slow = (31*slow + payoff)/32`, plus promotion after repeated positive use. These must be reused explicitly; none is a new153 contribution by renaming it after CMM or neuroscience.

### 8.1 Two actionable implementation observations

`search152` first collects eligible records by cloning entire `ExpandedRecord` values and then sorts them. A learned admission check applied after this step cannot recover its payload-copy cost. Use indices/header references for prefix/epoch/depth/score admission, and copy only selected payloads. The history prefix relation and typed validation must still hold; approximation may rank candidate work but cannot waive identity checks.

The root payoff passed to `memory.used` is calculated as `root.eval.cpu - (cpu_ns() - restore_c)` after the descendant loop. Descendant records also receive their individually measured publication costs. Thus root feedback includes elapsed work on other restored records, while those records are charged again in their own feedback. This is an attribution issue for learned per-record utility, not evidence that top-level runtime measurement is wrong. Measure each record's marginal publication/validation cost separately; debit shared lookup/sort overhead once at the decision level. If allocating shared overhead to records, choose weights a_i >= 0 with sum a_i = 1 and use g_i = saved_i - own_cost_i - a_i*shared_cost, so sum g_i is exactly the full net saving. A bytes or measured-own-cost allocation is a convention; it must not be presented as identified causal value.

### 8.2 Ten candidate deltas that go beyond152 catalog contents

The table is a bounded comparison against the inspected152 catalog/code, not an exhaustive absence claim across earlier history.

| ID | Precise additional construction | Existing152 component reused | Code-facing falsifier |
|---|---|---|---|
| D153-01 | **Conservative shared-cost attribution.** Record-specific marginal CPU plus a once-only shared decision cost; optionally allocate with a simplex weight. | Existing whole-pipeline costing and `ExpandedRecord.fast/slow`. | Sum attributed costs differs from measured ledger total, or root score changes merely because an unrelated descendant is restored. |
| D153-02 | **Zero-copy header admission.** Rank candidate indices by cheap features before cloning an expansion payload. | Header-first information action N152-R09 and bypass N152-C06. | A rejected record still clones policy/edges/history; use allocation/copy bytes and elapsed cost as direct observables. |
| D153-03 | **Normalized sparse synchronization feature bank.** Cross-correlate search-event features using per-pair (S,D) recurrences, in addition to existing independent fast/slow reward means. | CTM source plus existing two-timescale telemetry. | Exact recurrence differs from finite-history sum; shuffling time has no causal effect when temporal use is claimed. |
| D153-04 | **Directed lag feature.** K_ij <- rho K_ij + z_i(t-1) z_j(t), preserving direction of surprise then recall benefit rather than symmetric co-occurrence. | CTM temporal representation and event dependencies. | Reverse input event order; directed feature must change when the causal candidate relies on lag. |
| D153-05 | **Residual-corrected randomized audit.** Replace raw importance-weighted audit target A_i*g_i/q_i with h_i+A_i(g_i-h_i)/q_i; freeze h_i before inclusion. | N152-C08 randomized omitted-node audit. | Exhaustive finite Bernoulli enumeration fails unbiasedness, or q=0 is given unbiased credit. |
| D153-06 | **Plastic-routing intervention harness.** Add matched zero/freeze/shuffle variants of the within-episode feature-to-recall fast weights, preserving exact evidence state. | Existing typed memory and Sakana plasticity methodology. | Shuffling only fast state changes exact legal/evaluator facts, or the method claims plastic benefit without a causal difference. |
| D153-07 | **Learned sink with conserved probability mass.** Route a small controller softmax over candidate recalls plus no-recall; skipped probability remains real bypass and does not become fake evidence. | CMM sink mechanism and152 no-memory baseline. | All archived candidates low utility but controller cannot choose bypass; zero-cap path still performs expensive payload work. |
| D153-08 | **Adaptive surprise trace with lazy elapsed-time decay.** Update an eligibility scalar only on event arrival using exp(-delta_time/tau), not at every search tick; target delayed realized gain. | SNN/e-prop mechanism plus existing fast/slow states. | Lazy and dense reference traces disagree for identical timestamps; tick-rate changes spuriously alter decay measured in CPU/wall time. |
| D153-09 | **Residual feature learning under game holdout.** Train a small gain/cost predictor on universal search descriptors and separate game masks; evaluate on an entire excluded game family. | Existing native heterogeneous games,151 evidence component splits and152 label correction. | A held-out game's trajectories or evaluator observations enter fitting; micro-average hides a per-game regression. |
| D153-10 | **CMM-inspired summary exchange with typed payload isolation.** A tiny bidirectional attention module mixes only controller summaries; STM transformed view is consumed then discarded, LTM persists, immutable expansion evidence stays outside it. | Existing typed archive and official CMM semantics. | Summary attention overwrites evaluator epoch, history, exact proof status or empirical counters; an implementation lacking the full architecture is labelled an original CMM reproduction. |

For the present bounded implementation, D153-01/02/03/05 are the most direct bridge from theory to measured code. D153-06/07 can provide cheap discriminating ablations if a learned controller is added. D153-10 is a legitimate separate candidate whose extra training/runtime burden must be measured.

### 8.3 Derived audit variance reduction

Condition on a fixed candidate panel, its outcome values g_i and predictions h_i fixed before randomized inclusion. Let A_i be independent Bernoulli(q_i), q_i>0. Define

\[
\widehat G_{\rm residual}=\sum_i\left[h_i+\frac{A_i}{q_i}(g_i-h_i)\right].
\]

Since E[A_i]=q_i, each summand has expectation g_i, so E[Ghat]=sum_i g_i. Independence gives

\[
\operatorname{Var}(\widehat G_{\rm residual})=\sum_i\frac{1-q_i}{q_i}(g_i-h_i)^2.
\]

The existing raw Horvitz–Thompson construction is h_i=0 and has variance sum_i(1-q_i)g_i^2/q_i. Consequently a predictor satisfying |g_i-h_i|<|g_i| for every nonzero-variance term strictly reduces variance while preserving the same conditional mean. This is a proved conditional improvement to estimation, not a guarantee about neural generalization or playing strength. With adaptive audit choice, condition on the pre-inclusion information and use predictable q_i/h_i; do not train h_i on the very outcome before treating that outcome as unobserved. Cross-fitting by root/opening component is a straightforward implementation discipline.

### 8.4 Shape and unit contract for an economical neural controller

Use per-record features with explicit normalization: relative depth, normalized age, historical visits as a routing-only feature, fast and slow measured net nanoseconds divided by a fixed calibration scale, feature uncertainty, epoch compatibility flag, estimated evaluator cost, payload bytes and remaining budget. Controller outputs predicted improvement and cost separately, with a softmax/sigmoid admission or a small ranking network. Exact legality/history/epoch validity remains a separate deterministic precondition.

CTM-inspired synchronization updates use normalized dimensionless input features; its S,D coefficients are dimensionless. Eligibility decay based on wall seconds uses tau in seconds, while internal-tick decay uses tau in ticks; these cannot be mixed without a declared conversion. Prediction loss can be regression on realized net-cost or decision-loss reduction, but choice of units/price lambda must be explicit and frozen for the comparison. Training across games should normalize utility range and retain per-game results.
