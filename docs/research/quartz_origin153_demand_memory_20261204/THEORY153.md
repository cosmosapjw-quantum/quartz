# Quartz Origin153: demand-time dormant memory, priced work, and learning contracts

Date: 2026-12-04. Author: independent `mcts_theory` worker. Status: conditional derivations and specification arithmetic completed; native implementation and empirical performance are parent-owned. This is an intermediate integration note, not a claim that the full R/C loop is finished.

## 1. Directly inspected evidence and the change selected

The worker directly read Origin152 `THEORY152.md`, the candidate titles and initial detailed candidates in `MUTATIONS152.json`, headings of `RETENTION_LAWS152.md`, `COST152.json`, and `src/mcts/memory152.rs` relevant to capture and restore. Device source root was `/home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_20261204`.

Most attractive generic ideas already exist in 152: typed ownership, exact expansion revival conditional on first touch, structural join versus empirical evidence, lifetime break-even, root regret certificates, need times gain, teacher contamination, two timescales, and entropy-priced metacontrol. They must be reused with their original provenance. The current contribution is their concrete specialization to a demand-time journal that removes the expensive eager work seen in the observed 152 implementation.

The current eager path scans, clones and sorts eligible records before search; publishes many descendant expansions before the cold search reaches them; rebuilds/validates every retained legal edge; and after search runs a BFS that applies moves to materialize edge facts. The source explicitly reports `eager_structural_warm_search`, so nonzero policy TV in 152 is consistent with its declared semantics.

Direct calculations from the 621 paired records, taking the 69 adaptive cells per context:

| Context | Median all-in CPU ratio | Median physical-evaluator ratio | Median policy TV | Median lookup fraction of target lifecycle | Restore fraction | Capture fraction |
|---|---:|---:|---:|---:|---:|---:|
| repeat_root | 1.2568868 | 0.9848485 | 0.03125 | 0.0120109 | 0.2384583 | 0.1775470 |
| forward_descendant | 1.1008220 | 1.0 | 0.0 | 0.0003020 | 0.0140252 | 0.1221724 |
| trained_epoch | 1.1546125 | 1.0 | 0.1718750 | 0.0068352 | 0.2624604 | 0.1357875 |

Fractions are medians of per-cell fractions, not ratios of medians and not additive to one. They are descriptive target-run costs, not confidence estimates. Index lookup is a small part of the measured loss. Removing eager materialization and unnecessary capture is the primary hypothesis; index maintenance must still be priced.

## 2. Common mathematical and implementation conventions

An evaluator context `k` comprises rule/variant identity, all rule-relevant history, state and player perspective, horizon if the evaluator uses it, encoder/action-map revision, exact model function/weight identity, and the relevant evaluator random key. Rewards and policy masses are dimensionless. CPU costs below are in seconds; a decision-utility objective needs an explicit coefficient in utility/second. CPU and wall time are separate observables.

The sequential MCTS path is the initial scope. A cached deterministic evaluation is not a new independent return sample. Historical visit counts, virtual loss, pending requests and arena pointers are not copied into a fresh search. A hash locates candidates; exact context comparison establishes compatibility. When a model changes, the old evaluation is unavailable for exact reuse until re-evaluated, even if the structural history remains valid.

## 3. Proposition A: demand-time journal preserves the logical trace

**Reuse:** Origin152 Proposition 1, specialized to the proposed 153 evaluator seam.

Assume two searches have the same native rules, initial root, seed/stream, action ordering, tie handling, evaluator function and fresh statistics. Replace `evaluate(k)` only at the point where the ordinary search actually requests it. On a compatible journal hit, return exactly the same policy/value record as the evaluator would return. On a miss or bypass, invoke that same evaluator. Let the ordinary expansion code materialize children at the same first-touch boundary. Record observed results in an owned journal; do not pre-expand unvisited nodes.

Then, at each equal number of completed logical simulations, the selected actions, logical evaluation records, node/edge visits, backups and root teacher distribution are equal, subject to the declared floating-point determinism. Physical forward counts and work can differ.

**Proof.** Before the first selection the roots and statistics agree. Assume equality up to the next logical operation. Selection reads equal values, counts and coupled randomness. The same state therefore requests evaluation, or the same terminal branch returns its rule value. A journal hit returns the same record, while a miss directly computes it. The ordinary first-touch expansion and backup then apply the same updates. Induction covers any finite logical simulation budget. Neither the cache admission score nor the decision to bypass a lookup changes this proof, because fallback evaluates the same function.

**Structural scope.** A collection of owned full typed histories, evaluator records and rule identities defines a replayable partial rooted path graph: equal prefixes denote shared ancestors, and diverging next actions denote branches. Replaying an archived history can reconstruct its node after the original arena is dropped. That is sufficient for *replayable* dormant branching if actual later traversal and reconstruction are demonstrated. A journal of value numbers keyed only by board hashes would not establish this property. Retention of archived policy/value records alone must not be described as preserving every previously materialized edge or arbitrary graph node.

**Validation contract.** Compare no-memory and lazy arms at identical logical budgets. Require action equality, exact legal action sets, equal fresh visit vectors and policy TV zero within only the justified serialization/float tolerance. Include nonalternating-player semantics where supported; stale evaluator, different-history/same-board, forced hash collisions, source-arena destruction, and partial-prefix reconstruction. No inherited visits. A divergence is an implementation or determinism finding, not evidence of policy improvement.

## 4. Proposition B: complete cost identity and the actual break-even condition

Consider a finite collection of coupled equal-logical traces. Let `E` be the sequence of ordinary evaluator requests, `H` its exact-cache-hit subset, `f_e` the fresh forward work replaced at hit `e`, `q_e` the lookup/key/equality work on every attempted query, `r_e` the hit payload-read/validation work, `j_e` the incremental observation/journal work, `A` initial index/payload acquisition work, and `M` all promotion, eviction, cap enforcement and teardown work. These are disjoint event costs under an additive deterministic CPU-cost model. Ordinary common search and expansion work is `S`.

Then

`T_baseline = S + sum_E f_e`,

`T_lazy = S + sum_(E\H) f_e + A + M + sum_E(q_e+j_e) + sum_H r_e`,

and therefore

`T_baseline - T_lazy = sum_H(f_e-r_e) - A - M - sum_E(q_e+j_e)`.

**Proof.** Partition the event costs into the common search, fresh miss, hit replacement and memory-management categories and cancel only the common categories. No term is inferred from evaluator-call count.

**Useful consequence.** Positive saving requires actual avoided forward work to exceed *all* admission and serving overhead. On `N` equal-cost requests with hit count `h`, forward cost `f`, hit cost `r`, per-request lookup/journal cost `q+j`, and fixed setup/maintenance `A+M`, the threshold is

`h(f-r) > A+M+N(q+j)`.

If `f<=r`, this exact-reuse component cannot pay for itself in that fixed cost model. This is a local algebraic diagnosis, not a universal impossibility claim about memory.

**Index-only ceiling.** If indexing changes only an existing cost component `L`, even eliminating it entirely saves at most `L`. An additive baseline decomposition with replaceable fraction `rho` gives speedup at most `1/(1-rho)` when all new overhead is ignored. The 152 lookup fractions above therefore motivate eliminating eager restore/capture, not claiming large gains from a lookup table alone.

**Measurement limits.** Real hardware scheduling, allocator state, cache state and contention can change costs even for logically equal traces. Report complete paired CPU and wall measurements as the final empirical quantities; the event equation is a decomposition, with an explicit residual if event timing does not cover all measured work. A prior recorded forward duration is a forecast proxy, not the counterfactual fresh runtime of the current hit.

## 5. Proposition C: a learned query gate can preserve semantics while pricing its own work

Let the metacontroller observe cheap context `x` before a memory query. Conditional on `x`, let hit probability be `p`, mean fresh-work avoidance minus hit serving cost be `d`, and query overhead be `q`. In the additive one-request model, expected CPU saving from querying rather than falling back is

`g(x) = p(x) d(x) - q(x)`.

If valid bounds satisfy `p>=p_L>=0`, `d>=d_L>=0`, `q<=q_U`, then `p_L d_L>q_U` is a sufficient positive expected-saving condition. Conversely `p_U d_U<q_L` certifies that the queried path loses expected work under those bounds. Otherwise the evidence does not determine the choice; use a declared audit/exploration policy or a baseline fallback.

The proof is monotonicity of multiplication on nonnegative quantities. For variable signed `d`, use direct bounds on the joint expected saving `E[hit*(f-r)|x]`; do not multiply unrelated marginal bounds.

Because a skipped or unsuccessful query falls back to the same evaluator, every query policy retains Proposition A at fixed logical work. This converts uncertain cost prediction into a measured performance risk rather than stale-value contamination. Learn the gate on historical/calibration data, freeze it for evaluation and retain game-conditional costs. A biased estimate trained only on successful queries needs randomized audit events or a counterfactual logging design; absence of a hit after skipping is missing feedback.

**An independently useful filter extension.** Suppose an initial membership filter has no false negatives, false-positive rate `u`, cost `c_h`, and the exact follow-up check costs `c_v`. At compatible-hit frequency `p`, mean screening cost is `c_h+[p+(1-p)u]c_v`, compared with `c_v` for always checking. The filter pays only if `(1-p)(1-u)c_v > c_h` plus amortized maintenance. Exact validation after a filter-positive preserves semantics. Dynamic deletion must preserve the no-false-negative property; a casually cleared Bloom bit is invalid. This is a candidate, not a requirement to add a Bloom filter before profiling the simpler index.

## 6. Proposition D: bounded reinvestment under a physical-forward budget

Consider sequential simulations, each making at most one fresh evaluator call, with terminal and exact-cache hits requiring zero fresh calls. Charge the initial root forward if it occurs. Let `P` count *all* fresh calls, and let `L` count completed logical simulations. Before starting a simulation require `P < B_phys` and `L < L_max`. Then after it, `P <= B_phys` and `L <= L_max`. The algorithm halts in at most `L_max` simulations even if every remaining simulation is terminal or a cache hit.

**Proof.** Initially the root cost respects the budget or the run is rejected. Each new simulation increases `P` by zero or one and `L` by exactly one. Integer induction gives the bounds, and the finite increasing `L` gives termination. Batch or parallel paths that can launch multiple simultaneous evaluations need a reservation counter; this proposition does not cover an unbounded pending queue.

A cap such as `L_max=2 B_logical` is a declared experiment choice. If the usual no-cache baseline is stopped at exactly `B_logical` simulations while a reinvest arm uses the physical budget and larger logical cap, the stopping policies differ. Include a no-cache comparator with the same physical/logical stopping rule to isolate memory, because no-cache terminal simulations also cost zero forwards. Alternatively report the unequal stopping rule directly and restrict the claim to that comparison. Charge root calls consistently.

Physical-forward budget equality does not imply equal CPU, wall time, bytes or training cost. More completed logical simulations do not prove stronger finite-budget play: PUCT decisions can change nonmonotonically. Reinvestment is a mechanism whose decision and post-training effects require measurement.

## 7. Proposition E: exact fixed-logical learning control and the positive-effect estimand

Suppose baseline and lazy searches satisfy Proposition A, produce the same positions, legal masks, fresh visit targets and outcomes, and the downstream optimizer uses the same initialization, batch order and coupled randomness. If its update map is deterministic, every trained parameter iterate is equal.

**Proof.** Dataset equality follows by the search coupling, provided move sampling also uses coupled randomness. At optimizer step zero the parameters agree. Every later step applies the same function to the same parameters, sample and random input. Induction gives parameter equality.

This is a useful exact control. At equal logical search, a correct exact lazy journal predicts target equivalence and compute savings; it does not predict a better teacher. A positive learning-effect experiment therefore needs a different explicit mechanism: more search funded by measured saved work, or a separately defined replay/training schedule. Keep B versus L as the semantic control, and compare R versus the budget-matched no-cache arm for learning effect. A physical-query reinvest experiment is valid under its own resource estimand, but must not be called same-CPU training.

For future prioritized training replay, on a fixed dataset with per-example gradient `g_i`, target uniform objective and sampling probability `q_i>0`, the estimator `g_I/(N q_I)` is unbiased. Its squared-noise expectation is `sum_i ||g_i||^2/(N^2 q_i)-||mean(g_i)||^2`. Cauchy–Schwarz minimizes the first term at `q_i proportional to ||g_i||`; with a probability floor the constrained solution is a clipped/water-filled version. This is a concrete additional training mutation inspired by prioritized experience replay, not part of the exact-journal benefit claim. Stale gradient proxies and clipped importance weights require measuring their resulting bias/variance.

## 8. Proposition F: bounded tier updates and ownership/cost invariants

Reuse the 152 filters `f'=(1-alpha)f+alpha u`, `l'=(1-beta)l+beta u`, with `0<beta<alpha<=1`. If `|u|<=U` and initial values lie in `[-U,U]`, then both traces stay in `[-U,U]` because each update is a convex combination. Under constant `u`, errors contract as `(1-alpha)^n` and `(1-beta)^n`. This is a tracking property, not a prediction of beneficial retention.

A promotion changes the membership of one immutable payload owner from STM to LTM, or updates tier metadata of that same owner. Define payload IDs uniquely, index slots as references to IDs, and charged bytes as `sum_unique_payloads bytes + all metadata capacities + owned model/history data`. If every mutating transaction ends by evicting records until both record and byte constraints hold, the post-transaction storage bounds hold by construction. Temporary allocation peaks must be measured or included separately; the postcondition does not bound transient RSS.

Each compatible use event has one unique event ID and increments uses once. Cross-epoch revalidation creates or updates the new epoch record, and does not increment an old record's compatible-hit evidence. Promotion itself creates no new physical evaluation saving and no new training sample. Charge each actual copy/index update/eviction once; a source forward already necessary for the common baseline is not a second incremental capture cost, while a dedicated memory-source run is additional work and must be charged. The payoff proxy `historical_forward_cpu - current_hit_cpu` remains a forecast rather than a matched causal saving.

## 9. Additional constructive mutations not required for the first 153 implementation

### F1. Rent-then-retain admission for unknown recurrence horizons

For one exact context/epoch, remove a common per-request cached service cost. Let each fresh request then cost `d>0` extra, and let materializing a durable usable payload cost `w>0` (including any source evaluation needed to purchase it). Assume no eviction, no epoch change, fixed costs and no holding price within the episode. The unknown request count is `N`. Define `m=ceil(w/d)`. Serve requests 1 through m-1 fresh; if request m occurs, purchase before serving it.

If `N<m`, online cost is `Nd<w`, equal to `OPT=min(Nd,w)`. If `N>=m`, online cost is `(m-1)d+w<2w=2OPT`. Hence the policy is strictly 2-competitive in this model. When `w/d` is an integer, the ratio is at most `2-d/w`.

The mapping is a compact recurrence/ghost header first, durable payload only after sufficient repeated demand. It is the classical online rent-or-buy idea applied to this archive, not a newly invented theorem. Repeated epoch invalidations, a byte-constrained cache or variable costs require an amended analysis. The rule is attractive because 152 forward-miss cases paid capture despite negligible later reuse.

### F2. Evidence-weighted mutation with uncertainty-aware improvement bound

Let candidate prior probabilities `q_i>0` sum to one, estimated net gains be `g_hat_i` in a common utility unit, and `tau>0`. Maximizing `sum p_i g_hat_i - tau KL(p||q)` over the simplex yields `p_i*=q_i exp(g_hat_i/tau)/Z` by Lagrange multipliers. Concavity makes this the unique maximizer. Comparing its objective to `p=q` gives `sum (p_i*-q_i) g_hat_i >= tau KL(p*||q)`.

If all true gains satisfy `|g_i-g_hat_i|<=delta`, then

`sum (p_i*-q_i)g_i >= tau KL(p*||q) - delta ||p*-q||_1`.

This supplies a checkable sufficient threshold for a positive expected-gain shift. It does not certify noisy historical estimates by itself. Fit scores using matched candidate/baseline pairs and game-stratified estimates; preserve a positive exploration prior for new/revived components. Failed whole candidates can contribute a positively identified component without treating their old whole-system score as current evidence.

## 10. Literature actually checked and what it supplies

Only primary texts or official author/conference repositories underpin the scientific claims. Discovery via SciSpace independently returned Hay–Russell and Tolpin–Shimony; its summaries are discovery aids, and the full source boundaries below govern reuse.

1. Kocsis & Szepesvari (2006), *Bandit Based Monte-Carlo Planning*. Primary PDF: https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Kocsis%2BSzepesvari%3A2006.pdf . Search ref `turn928909773search7`. Supplies UCT finite-horizon/discounted consistency with assumptions. This is not a theorem for arbitrary PUCT memory schedules.
2. Hay, Russell, Tolpin & Shimony (2012), *Selecting Computations: Theory and Applications*. https://proceedings.mlr.press/r10/hay12a.html ; ref `turn345258540view1`. The Bayesian metalevel objective values improvement in the final choice and subtracts computation cost. It supports pricing queries, not a numerical CPU proxy or a proof of universal MCTS improvement.
3. Coquelin & Munos (2007), *Bandit Algorithms for Tree Search*. https://chercheurs.lille.inria.fr/munos/papers/files/RR-6141.pdf ; refs `turn345258540view3`, `turn466481872view3`. Directly read warning that internal-node returns are not identically distributed and that ordinary UCT bonuses need not be valid node-value confidence bounds. Smooth-tree bounds require their smoothness premise. Do not attach iid Hoeffding coverage to unrestricted neural MCTS backups.
4. Mattar & Daw (2018), *Prioritized memory access explains planning and hippocampal replay*. https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/ ; refs `turn928909773search5`, `turn345258540view2`. Supports gain times need as a normative retrieval priority. It explicitly does not provide the efficient process-level index that finds the desired memories. That is part of the project's algorithmic work. A later `find` returned a recaptcha page; the earlier successfully retrieved primary text supplies the evidence.
5. Schaul et al. (2016), *Prioritized Experience Replay*. https://arxiv.org/html/1511.05952v4 ; ref `turn466481872view0`, abstract ref `turn345258540view0`. Supplies stochastic prioritization, diversity and importance-weight correction. Our fixed-dataset gradient variance calculation is directly derived; DQN results do not establish Quartz learning gains.
6. Karlin, Manasse, Rudolph & Sleator (1988), *Competitive Snoopy Caching*. Author paper copy: https://courses.csail.mit.edu/6.895/fall03/handouts/papers/snoopy-cache.pdf ; refs `turn390463558search17`–`search19`. Supplies the original online retention-cost tradition. The rent-or-buy bound above is shown directly rather than importing its more complex caching theorem.
7. Bloom (1970), *Space/Time Trade-offs in Hash Coding with Allowable Errors*. Primary copy: https://pages.cs.wisc.edu/~markhill/restricted/cacm70_bloom.pdf ; ref `turn994604012search8`. Supplies cheap negative membership screening with false positives. The explicit gain condition above is our adaptation; a Bloom filter is an optional candidate after simpler indexing is measured.

Root should open cited URLs/refs itself before using their citation references in a final answer.

## 11. Executed symbolic and finite checks

Wolfram Language clean verification returned:

- For Gaussian one-step VOI `s phi(d/s)-d Phi(-d/s)` at gap `d>0`, derivative with respect to `s>0` equals `phi(d/s)>0`; at zero gap it is `s/sqrt(2 pi)`. This is a Gaussian surrogate, not an assumption imported into the native journal.
- Two-candidate entropy objective second derivative is `tau/((p-1)p)<0` for `0<p<1,tau>0`. A previous stationarity call returned zero with unrelated symbolic/limit warnings; the clean derivative call returned no warning.
- Gradient example `[1,2,3]`: uniform-sampling weighted-gradient variance `2/3`, norm-proportional sampling variance `0`.

Local Python exact-fraction/seeded checks are in `mcts_theory_checks153.json`: 750,000 rent-or-buy triples had maximum ratio 1.99; 10,000 randomized KL robust-bound checks had minimum nonnegative slack 0.0088296517; 10,000 exact-index queries over 2,000 records with intentionally severe 13-bucket collisions matched full-scan candidate sets. These are specification-level finite checks. Native Quartz correctness remains a separate execution obligation.

## 12. Immediate handoff

Implement the evaluator journal at the actual native evaluation call, exact context/model identity, bounded metadata and payload ownership, current-query fallback, and ordinary first-touch expansion. Add separate fresh, cache and logical counters. Finish the no-memory/lazy equal-logical identity check before using reinvestment results. Price the full lifetime, then use the physical-query reinvest arm under a declared stopping contract and an appropriate no-cache comparator. Evaluate training as a separate target/risk/playing-strength experiment. Archive B/L equivalence as a control rather than a failed attempt to improve labels.

The positive result to seek is: preserved fixed-logical behavior with lower total work, followed by independently observed better decisions or learning when that saving is spent. Each link has a concrete measurable contract.

## 13. Integration refinements binding for153

All four arms fresh153, lazy153, physical153 and reinvest153 use one shared History152 TT/config/root/ordering path. No speculative successor application is permitted during archive lookup because it could change history-ID allocation. fixed-logical arms take B simulations; physical arms charge root and stop under P<B and L<2B, with physical cap precedence and conservative stopping even if subsequent steps could be free. Engine logical evaluator requests must not be confused with physical forward calls.

Exact first-touch equality is a deterministic finite-trace theorem with complete assumptions, not a speed or strength theorem. Full-cost identity uses disjoint categories and a measured residual on real hardware. Every archived duration is only a forecast of a currently avoided forward. Byte limits are post-transaction ownership bounds; observed peak RSS is separate.

R06 independent refinements: d(x)=E[f-r|hit,x]; include root in E; optimizer state includes moments, buffers, schedules and deterministic batch/RNG state. Shared charge coefficients sum to one. Exact payload retains order; no speculation during lookup. The reviewer candidate table is advisory; STAGES153/MATHHARNESS153 govern admitted candidate IDs.
