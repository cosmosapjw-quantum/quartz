# Origin153 independent theory review (R6)

Reviewer: `neuro_literature`, independent of the author of `mcts_theory_notes.md` and of native implementation. Date: 2026-12-04 (Asia/Seoul). Review scope: read-only theory and existing152 code/candidate comparison. This reviewer made no repository edits, commits, native builds, or game runs. The local artifact is an intermediate integration deliverable for root.

## Decision

**The demand-time journal plan is mathematically coherent and can proceed to implementation with the explicit contracts below.** Propositions A–F and the two reserve constructions are accepted as conditional results after the listed scope clarifications. No universal playing-strength or neural-training improvement follows from them. The positive performance question is correctly reduced to a measured full-cost comparison, followed by a separately budget-matched reinvestment experiment.

There are four implementation-sensitive conditions to settle before native results are called validated: identical TT equivalence across comparator arms; physical-forward accounting that includes the root and uses the same stopping rule; once-only complete cost attribution; and deterministic-data/optimizer conditions for the learning-null control. These are concrete requirements on the selected implementation, not requests for additional research gates.

## Inspected inputs

- `/workspace/scratch/65059a36fd14/mcts_theory_notes.md`, complete.
- `/workspace/scratch/65059a36fd14/mcts_theory_checks153.json`, complete.
- Origin152 `MUTATIONS152.json`, all 853 lines, remotely read. It contains 20 candidates, R01–R10 and C01–C10, and records baseline `58a044e2588a81ae21e9c52a808b80a93ad117ea`.
- Origin152 `src/mcts/memory152.rs`, first 350 lines, remotely read. In particular, History152, EpochBytes, ExpandedRecord, Memory152::used, eligible-record cloning and the root/descendant restore accounting were inspected.
- Official CTM/CMM/Plastic-CTM sources described in `neuro_research_notes.md`.

The reviewer did not independently reconstruct the author's 621-row cost aggregation, its 750,000 ski-rental cases, 10,000 KL cases, or 10,000 index queries from source code. The provided JSON reports those checks but does not itself contain a generator or input rows. They may be cited as author-provided specification checks; they are not a second independent native validation. Their mathematical statements were independently checked below.

## 1. Proposition A: exact logical trace

### Accepted argument

The induction is valid when both arms implement the same logical transition system and memoization substitutes only an identical evaluator response at an ordinary request boundary. An exact response includes policy action ordering and the numeric values consumed by expansion. Historical statistics remain cold. The policy target at a fixed completed-logical-simulation count is therefore equal under coupled deterministic conditions.

### Required explicit premises

1. **TT equivalence and graph semantics are identical.** Existing152 `History152::tt_hash` returns `tt_mix64(history_id)` rather than the underlying game's TT hash. If the no-memory arm uses the inner game key while the lazy arm uses History152, the two arms can merge different paths and the induction premise fails. Baseline/lazy/reinvest must share the same wrapper, canonical history identity, TT capacity/replacement policy and pointer-independent equality rules, or comparison must explicitly account for the changed algorithm. A journal may be stricter than the TT for evaluator reuse, but it must not silently change the baseline's TT merging relation.
2. **Ordered evaluator payloads agree.** Equal legal sets and equal policy maps do not suffice if an implementation tie-breaks by vector order. Example: `[(a,.5),(b,.5)]` versus `[(b,.5),(a,.5)]` can choose different actions with a first-maximum readout. Preserve the evaluator's order, or canonicalize identically in both arms.
3. **Random tape consumption is coupled.** Skipping a forward must not shift a shared RNG used later by MCTS. Example: fresh evaluation consumes draw .1 and selection consumes .9; a cache hit that skips the first draw exposes .1 to selection. Exact numeric evaluator output alone cannot prevent this difference. Use a deterministic evaluator or separate/counter-based random keys. A stochastic gate must also have its own stream if its draws differ between arms.
4. **Root initialization uses the same boundary.** Include initial root evaluation, root expansion, prior normalization, terminal shortcuts, tie handling and any root-noise/readout sampling in the coupling. Fixed logical counts must use the same convention about whether root initialization is included.
5. **Floating-point determinism is an explicit scope.** Serial native arithmetic and exact serialized payloads can support equality. GPU nondeterminism, changed batch shapes or changed order of reductions require a justified tolerance and do not establish bit identity by theorem alone.

### Minimal discriminators

A same-state/different-history fixture; a transposition diamond with two paths to a shared board; forced hash collisions with equality confirmation; equal-prior ties with payload order preserved; and a source arena destroyed before later demand-time reconstruction. These distinguish the actual failure mechanisms. Repeating all unrelated correctness tests is unnecessary.

### Admissible wording

“At the same completed logical budget, the lazy journal preserved the declared comparator's root target/visit trace on the tested inputs” is supportable after execution. “It preserves ordinary MCTS universally” needs the full assumptions above. If archive records retain only full histories and evaluator payloads, call the structural operation **demand-time expansion reconstruction**. That representation does not retain every old edge or arbitrary graph topology; existing152's richer retained-edge lifecycle remains separately sourced evidence.

## 2. Proposition B: cost identity and payoff attribution

The additive partition is correct. Define evaluator-request set E to include the initial root request when it is physically performed. Acquisition A must include a dedicated source run if that run exists only for memory. If the source computation belongs to both comparator lifecycles, charge its common cost in both and only the extra observation/storage work as incremental.

The actual observed equality is generally

`Tbaseline - Tlazy = avoided_forward_proxy - measured_memory_overhead + residual`,

where the residual accounts for uncaptured work and hardware-dependent differences. A historical forward duration estimates avoided work; it is not the exact counterfactual duration of the missing forward. Complete paired CPU/wall measurements remain the empirical result.

### Concrete152 issue to correct in153

In the inspected source, the root record receives `root.eval.cpu - (cpu_ns() - restore_c)` after descendant restoration. Descendants also receive their individual publication debits. Thus the per-record learning signal can debit descendant work once to its own record and again to the root. This finding concerns attribution used by retention/promotion, not the accuracy of top-level elapsed CPU.

Use own marginal costs plus a decision-level shared cost. If shared cost is allocated, require nonnegative a_i summing to one:

`gain_i = avoided_i - own_cost_i - a_i*shared_cost`.

Then the sum is the once-only net ledger. In a deterministic illustration with avoided costs 100+100, root/descendant costs 10+20, and shared cost5, true saving is165. Charging root the combined30, descendant20, and shared5 gives145, a double debit of20. The numbers illustrate the mechanism and are not measurements of Quartz.

### Zero-copy ordering matters

152 clones whole eligible records before sorting. Applying a gate afterward cannot eliminate their copying cost. A demand journal/index should select IDs or borrowed headers first and materialize/copy only a verified demanded payload. A first-touch path also removes eager native edge construction and BFS capture work; this is more material than optimizing a small lookup fraction alone.

## 3. Proposition C: learned query gate

The sufficient bound is correct under its stated nonnegative component bounds. Write `d(x)=E[f-r | hit,x]`, so `p(x)d(x)=E[1_hit(f-r)|x]`; defining d as an unconditional mean would make the product incorrect. For signed costs or correlated components use a direct bound on the joint quantity.

The gate itself, feature construction, journal maintenance on misses, and observation work must be inside q or the separate complete ledger. A cost prediction's validity is empirical unless certified bounds exist. The controller may query or bypass without changing exact fixed-logical semantics, provided failed/skipped queries fall back to the same evaluator and use independent randomness.

The proposed membership filter formula is valid for compatible-hit frequency p and conditional false-positive frequency u on nonmembers. Dynamic deletion and epoch changes require a maintained membership universe. This remains a reserve until profiling demonstrates a reason to add the filter.

## 4. Proposition D: root-inclusive physical caps and terminal steps

The induction is correct for a sequential path where each completed simulation performs at most one paid forward and where the root's paid call is charged first. Initialize P after the root operation; verify `P<=B_phys` or reject a run that cannot initialize within its cap. If any path can perform a revalidation plus another forward in one logical simulation, the one-forward premise must be revised or an evaluator-boundary reservation must enforce the cap.

The rule `P<B_phys` before starting a simulation is **conservative**: once P equals the cap, it also stops simulations that would have been free terminal/cache steps. This does not violate the proposition. It just specifies a particular stopping algorithm and should not be described as maximizing all available free continuation. Continuing after cap requires a separate mechanism that can decline a paid expansion without leaving partial state; that extension is not required for153.

Baseline physical comparator must have the same root charge, `P<B_phys` guard, L_max, terminal handling and final readout as the reinvest arm. A fixed-logical baseline is still valuable for semantic control, but it cannot by itself isolate cache-enabled reinvestment because terminal simulations are free for it too.

The reviewer independently exhaustively checked 2,540 tiny cases: B_phys=1..5, L_max=1..7, root charge0 or1, and all binary sequences of simulation-forward demands. All satisfied P<=B_phys and L<=L_max with this guard. These are specification checks, not native execution.

Root-inclusive budget equality does not establish same CPU, wall, bytes or training-generation cost. More logical simulations provide additional search work but do not prove monotone finite-budget policy improvement.

## 5. Proposition E: deterministic training null

The optimizer induction is correct. Expand its state from parameters alone to **parameters, optimizer moments, model buffers and scheduled hyperparameters**. Data equality requires coupled action sampling and the same continuation positions/outcomes as well as equal policy targets. Batch order, dropout/noise, augmentation, numerical mode and early-stop criteria must be identical or controlled.

A fixed-logical B/L experiment predicts equal teacher targets. If a deterministic small-network training run uses those equal data and equal update state, equality of trained tensors is an informative null control. It should not be scored as failure of memory. If physical-reinvest R changes the targets, compare it against the matching no-cache physical arm; this is the positive-effect estimand. Also report generation costs so it cannot be mistaken for same-CPU training.

The prioritized-gradient reserve derivation is correct for a fixed uniform objective and positive sampling probabilities. The full importance correction is essential; clipping or stale proxy priorities changes the claim. Neither a lower training loss nor reused training trajectories establishes generalization.

## 6. Proposition F: tiers, counters and ownership

EMA boundedness and contraction follow by convexity. Existing152 already has fast and slow filters and promotion after repeated beneficial use, so these are inherited mechanisms.153 can test them on the new demand-time event stream, with exact attribution and full cost measurement.

An index reference, STM membership and LTM membership must refer to one immutable payload owner, not be three counted copies. Promotion changes tier metadata/ownership; it creates no new evaluator saving, visit, or independent training example. A payload surviving the old arena and serving a later query establishes durable demand reuse only when reconstruction is actually executed.

Define the charging convention for static owner objects, model identity bytes, vector capacities, table slack, history storage and shared references. An empty archive can have nonzero allocated overhead. Post-transaction byte bounds are not peak-RSS bounds, and temporary clones before cap enforcement can exceed them.

Use a unique query/event ID for use accounting. Multiple internal aliases of one compatible hit within the declared event must not manufacture a second promotion credit. A genuine subsequent search query may count as another use. Revalidation under a new epoch creates current evidence; it cannot count as a compatible old-epoch hit. Test repeated-query promotion separately from the source acquisition cost, which belongs to the lifetime ledger.

## 7. Reserve proof review

### Rent-then-retain

For m=ceil(w/d), N<m implies Nd<w and N>=m implies Nd>=w. The two branches in the note therefore establish the stated strict2 bound for positive fixed d,w, no eviction, no epoch changes, and no holding cost. The scope must remain this single-context finite model. With request-boundary durable acquisition, no later fresh request is charged again. This is a direct application of an established online rent-or-buy argument, not a literature-novel theorem.

### Entropy-regularized mutation allocation

Positive prior q_i, tau>0 and a finite simplex give the unique optimizer `p_i proportional to q_i exp(g_hat_i/tau)`. The robust bound follows by evaluating the optimum against q and bounding the estimation error by delta times L1 distance. It is valid as written. A posterior best-probability interpretation would be unjustified. Candidate outcomes must use comparable utility units and scope, while source receipts are credited once.

### New residual-audit extension

For predictions h_i fixed before independent Bernoulli(q_i) inclusion A_i, the estimator `sum[h_i+A_i(g_i-h_i)/q_i]` has mean sum g_i and variance `sum[(1-q_i)(g_i-h_i)^2/q_i]`. This refines152's raw HT audit without changing its conditional target. The reviewer independently enumerated four outcomes for q=(1/4,1/2), g=(4,-2), h=(3,-1): both means equal2, raw HT variance52 and residual variance4. Native audit integration is an **unimplemented reserve**.

## 8. Twenty stage-specific153 application candidates

**Novelty scope:** the delta column compares against the twenty entries of the inspected152 registry and the inspected implementation. It asserts only that the stated additional application is not the same152 entry under a new name. It is not a claim of literature novelty or exhaustive absence from every earlier Quartz artifact. Root should preserve existing canonical IDs and resolve any older match by reuse. “Reserve” means no implementation or efficacy is claimed by this review.

| Stage / proposed ID | Application candidate | Prior152 basis and concrete153 delta | Discriminator / status |
|---|---|---|---|
| R01 / N153-R01 | **Rent-then-retain admission with ghost recurrence headers** | R02's tiers and R10's retention option are specialized to fixed-cost unknown recurrence with m=ceil(w/d), durable acquisition only after threshold. | N<m stays rent; N>=m respects the strict2 model bound. **Derived reserve; no native implementation claimed.** |
| R02 / N153-R02 | **CMM retained-read versus consumed-read ablation** | Distinguish one-shot use of an archived view from persistent LTM ownership across repeated demands, beyond152's always-retained useful record. CMM motivates transient STM view versus persistent LTM roles. | Repeated exact requests must show different retention/hit lifetimes; neither arm may clone empirical evidence. **Experiment reserve.** This is a CMM-inspired ablation, not the original CMM algorithm. |
| R03 / N153-R03 | **Identical TT equivalence coupling across memory and no-memory arms** | C01's typed restore identity is extended to a coupled full-search transition relation, including TT merges, root initialization and ordered payloads. | A transposition diamond or history-distinct same-board state must not receive different TT policies between arms. **Required active comparison contract.** |
| R04 / N153-R04 | **Joint signed hit-benefit admission** | C06's forecast gate is refined from product intuition to the conditional joint quantity E[1_hit(f-r)|x], permitting signed serving margins. | Correlated high-cost hits must not be credited using incompatible marginal averages. **Derived reserve; simple deterministic fallback remains valid.** |
| R05 / N153-R05 | **Residual-corrected omitted-node audit** | C08's raw HT audit adds pre-inclusion h_i control variates with an explicit variance expression. | Exact finite-panel mean retained; poor h can increase variance and must be observed. **Derived and specification-checked reserve.** |
| R06 / N153-R06 | **Directed synchronization of surprise and later recall payoff** | Existing two scalar EMAs become lagged cross-features K_ij<-rho K_ij+z_i(t-1)z_j(t), inspired by temporal neural processing. | Reversing event order changes directed features; no change to factual payload. **Unimplemented reserve.** |
| R07 / N153-R07 | **Amortized journal compaction using a maintenance potential** | C03/C06 byte/cost accounting adds a rebuild threshold based on tombstone/live ratio and amortized accounting, avoiding repeated global cleanup. | Charge rebuild work once; adversarial alternating insert/evict stream cannot cause unreported quadratic work. **Unimplemented analysis reserve.** |
| R08 / N153-R08 | **Paid-forward stopping with an explicit terminal opportunity comparator** | C06's cost gate is extended to equal physical caps and equal terminal/cache stopping rules across arms. | No-cache terminal-heavy cases cannot be granted a different stopping policy. **Derived active budget contract.** |
| R09 / N153-R09 | **Online byte-time price feedback for retention** | R10's fixed byte-time price becomes a projected dual update lambda<-max(0,lambda+eta(bytes-B)), while hard caps remain enforced. | A price adjustment alone cannot replace actual cap enforcement; evaluate thrashing after workload change. **Unimplemented reserve.** |
| R10 / N153-R10 | **Exact teacher and optimizer null under logical-trace coupling** | C04/C05's real training and label correction are complemented by a deterministic no-change prediction for pure memoization. | Equal data/update state produce equal learned tensors; any deviation diagnoses implementation or randomness. **Derived active learning control.** |
| C01 / N153-C01 | **Demand-time expansion reconstruction at the evaluator seam** | C02's eager reattachment becomes reconstruction only when ordinary MCTS requests the archived history. | No unvisited descendant is pre-expanded; zero fresh visit inheritance. **Selected construction; implementation owned by root.** |
| C02 / N153-C02 | **Borrowed-header identity lookup before payload copying** | R09's header inspection is placed before152's eligible whole-record clone/sort step. | Rejected/missed requests do not clone policy/edge vectors; measure copies and latency. **Selected construction, native validation pending.** |
| C03 / N153-C03 | **Single-debit root and descendant gain attribution** | R06/C06 complete-cost accounting removes root elapsed-time subtraction that includes descendants already debited elsewhere. | Sum attributed own/shared costs equals the complete ledger; unrelated descendant work does not alter root own cost. **Concrete correction selected for implementation.** |
| C04 / N153-C04 | **Observation journal replacing post-search edge BFS capture** | R01/C03 owned payload acquisition uses actual evaluator observations, rather than regenerating all retained successor facts after search. | No capture-only apply_move walk remains; future expansion still validates native legality at first touch. **Selected construction, preserves a narrower replayable payload scope.** |
| C05 / N153-C05 | **Demand-triggered stale-epoch branching** | R07/C04 revalidation occurs only at a visited state rather than on all eligible stale records before search. | Unvisited stale records trigger zero forwards; demanded stale records pay exactly current evaluation. **Selected construction, native validation pending.** |
| C06 / N153-C06 | **Root-inclusive physical-work reinvestment with a finite logical cap** | Existing physical accounting receives an actual alternative stopping arm plus matched no-cache comparator. | Root+simulation forwards never exceed B; terminal-only paths halt by L_max. **Selected experiment, native validation pending.** |
| C07 / N153-C07 | **Promotion/demotion hysteresis driven by inter-query spacing** | R02's positive-repeat promotion gains a lower demotion threshold and elapsed-demand decay, preventing oscillation after a regime change. | Alternating borderline payoffs cannot flip tiers every event; cold entries relinquish capacity. **Unimplemented reserve.** Existing152 promotion tests remain inherited validation. |
| C08 / N153-C08 | **Frozen/zero/shuffled fast-routing state intervention** | C10's resource-conditioned candidate reuse adds causal checks for Plastic-CTM-inspired routing rather than assuming plastic state is used. | Interventions leave typed evidence untouched; a plasticity efficacy claim needs an observed downstream difference. **Unimplemented reserve.** |
| C09 / N153-C09 | **Gradient-norm-prioritized training replay with exact importance correction** | C05/C07's target construction receives a separate variance-oriented sampling policy preserving the uniform training objective. | Finite-dataset gradient expectation unchanged; clipping and q=0 invalidate exact unbiasedness. **Derived reserve; no new trained-model claim.** |
| C10 / N153-C10 | **Game-conditional entropy-regularized mutation weights** | C10's Pareto archive and inherited once-only evidence bank receive q_i exp(g_i/tau) allocation under scope-matched utility and uncertainty. | A duplicated receipt cannot change weights; incompatible game/cost evidence is not pooled without declared normalization. **Derived candidate; actual harness integration is root-owned.** |

## 9. Freeze recommendation and allowed result language

Proceed with the lazy observation journal, first-touch reconstruction, single-debit cost feedback and the explicitly matched physical-work reinvestment arm. Preserve inherited152 mechanics and their provenance. The planned repeated-query LTM check is meaningful when it reports actual compatible uses, payload ownership, complete lifetime cost and no additional evidence credit from promotion itself.

Before native checks, label implementation assertions pending. After passing fixed-logical tests, report the observed scope of identity. After timing, report the actual full-cost ratios and residuals. After real training, report the deterministic null and any independently measured R-versus-physical-baseline learning difference. These are distinct conclusions; success in one does not substitute for another.

No further general theory review is needed before this bounded implementation. New failures should be diagnosed at the corresponding concrete contract and corrected there.
