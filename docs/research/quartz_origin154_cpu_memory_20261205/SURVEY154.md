# Origin154 bounded evidence and asset survey

Read-only survey of Origin153 at `e32108111b7ae665b57efe041fb937d45e7a0d47`, performed on 2026-12-04. Remote worktree was clean at the first read. No engine game, native search, inference, source edit, publication, install, or permission change was performed by this survey. Full selected source bytes, raw failure logs, identities, and public literature retrievals are in the adjacent JSON evidence files. This is a proposal input to R10, not an implementation or result for Origin154.

## 1. What the Origin153 evidence actually says

The final replication report `REPRO_RESULTS153.json` has 3,312 raw cost cells, 1,656 paired comparisons, and 828 exact fixed-logical trace pairs across three windows. The across-window trace-difference map is empty. Its SHA is `719fd515f2335d5aab064f44be3f94689334ae594c5557f5fca711dd6e22b302`. Fixed-logical L/F geometric CPU ratio is 0.9697370493; physical-budget R/P is 1.0177764790. The corresponding family-macro log2 ratios are −0.0443344909 and +0.0254207558. These are finite workload summaries; they do not establish an equal-CPU strength improvement.

The canonical first window already showed the key negative result: repeat8 physical reinvestment increased logical simulations by a factor 1.9032 while CPU rose by a factor 1.1935. The trained-epoch context produced no physical-forward saving and approximately 2.3% CPU overhead. Therefore, a useful next memory mutation must reduce acquisition, admission, and retained-record interference costs, not merely increase cache hits or logical iterations. The native search diagnostic was 38 wins, 35 losses, and 19 unknowns in 92 games; the loss diagnostic after matched training was favorable by 0.1128406604, but neither is a general strength or equal-CPU training result. Exact fixed-logical teacher controls yielded 46 equal F/L model pairs; this is expected under exact memoization.

The external campaign started all 76 planned games. It produced 2 wins, 58 losses, and 16 unscored cases: 12 ply censors plus 4 MoHex crashes. Both wins were against the OpenSpiel decision route after actual opponent searches. Policy-only NN7 and Rapfi NNUE routes performed 42 decisions and zero opponent searches in total; they must remain separate from searched-engine evidence. See `current_asset_evidence.json` for the final external summary and raw-receipt identities.

## 2. MoHex: four actual failures, two identical failure histories

All four records have `status=EXECUTION_FAILED`, `native_wdl=null`, `native_exitcode=0`, `external_exitcode=-11`, and `error=RuntimeError('engine EOF, returncode=-11')`. Neither close-error field is set. These were SIGSEGV failures during a `genmove` request, not a timeout, native process failure, successful game with a bad close, or scored loss/win. Wall time was approximately 0.95–1.39 seconds; external peak RSS was approximately 784 MiB. SIGSEGV alone does not prove an out-of-memory cause.

| Native side | Actual arms | Complete accepted history before failure | Failing command | External completed decisions / attempts |
|---|---|---|---|---|
| First / black | physical153, reinvest153 | `[24,18,1,16,17,8,15,11,4,10,12,7,21]` | `20 genmove white` | 5 / 6 each |
| Second / white | physical153, reinvest153 | `[24,18,8,4,17,12,6,11,13,3,7,21,22,0]` | `21 genmove black` | 6 / 7 each |

The native states were nonterminal, with 12 and 11 legal moves respectively. Thus the two arms did not create four independent failure mechanisms; they reproduced two histories. Individual JSON and both stdout/stderr SHA values are retained in `MOHEX154_DIAGNOSIS.json`.

### Localization from logs plus source

The preceding MoHex decisions were handled by determined-state / virtual-connection logic. All four stderr streams end after the fill-in-removal message, the message that the best move cannot be determined, and the `MoHexPlayer::Search()` parameter block. They contain no `Time for PreSearch` completion message. Source `src/mohex/MoHexPlayer.cpp` first prints the parameters at lines105–106, then calls `PerformPreSearch` at lines113–114, then prints its elapsed time at line122. `PerformPreSearch` first calls `Resistance::Evaluate`, then sorts candidate moves, runs one-ply `TryMove`/`UndoMove`, and updates the consideration set. Root shared-data construction, subtree reuse, and actual UCT search come afterward, at lines127–163.

**Inference:** the first suspect is the one-ply pre-search region, including resistance calculation and fill-in-related board updates. The retained output is much less consistent with a failure in subtree reuse, which is reached later. The exact crashing instruction is **unresolved** because there is no retained stack trace or core. The hand-written resistance solver tolerates singular systems but also assumes nonempty dimensions; that is a source fact, not proof that a zero-sized system caused these crashes. Do not report an exact C++ root cause until a bounded replay/backtrace establishes it.

### Smallest repair candidate for after R10

Add exactly `param_mohex perform_pre_search false` to a new154 MoHex constructor, retaining the actual MoHex executable and the existing 5×5, no-swap, single-thread, max_games128, max_time1 contract. The parameter and setter exist in this build. This bypasses the localized optional one-ply phase without replacing MoHex by a fallback policy. It changes the opponent search configuration, so disclose and freeze it as a new route configuration; do not retroactively relabel153 failures.

This is an **unexecuted repair hypothesis**. After R10, first replay both exact accepted histories and issue the failing `genmove`, preserving stdout/stderr and clean process exit. For a discriminating probe, also require evidence that the repaired route enters and completes ordinary search when the position is not solved by pre-search-independent endgame logic. Then run the four planned new154 matches, preserving any new crash as unscored. If it still crashes, use the already installed `gdb` to capture the failing frame and choose a narrow repair; do not accumulate arbitrary parameter changes. `reuse_subtree false` is a secondary diagnostic, not the first evidence-based fix. Any deterministic seed change should be declared separately and not credited as the crash repair.

### Standalone MoHex data dependency

The executable SHA is `fbd353a300b31bb9da9f05f97099d60e0a201c648a9ad25bd475fc80db1c3f94`; its source checkout HEAD is `95614769bafc9850a3cc54974660bb1795db6086`. Compile flags contain `-O3 -DNDEBUG`, and hard-coded `ABS_TOP_SRCDIR` / `DATADIR` point to `quartz_multigame_assets_20261130/mohex-src/share`. Pattern loading reads four MoHex gamma files plus other fill-in/VC data. The153 asset snapshot includes the binary but no MoHex share data. This is a concrete external-runtime portability gap, not a failure of the previously demonstrated native-only restore.

`MiscUtil::OpenFile` searches the executable directory before those hard-coded directories. Therefore154 can snapshot the small share files, map them by SHA, and materialize the binary together with those files in its restored runtime directory. The source-to-byte map for all19 share files is in `mohex_linear_solver_data_paths.json`. No copy was performed during this survey. Normal OS libraries remain ambient dependencies unless separately declared.

## 3. Engine and rule scope

The native binary covers six game families and 23 declared lanes. The current registry has 14 named entries; selected Rapfi AVX2 is a separately registered fifteenth required input. Fresh reads show all14 registry paths present with unchanged hashes, and the selected AVX2 binary is present, executable, and unchanged. All registry entries are inputs, not distinct engines. `x1_model` is the same path and SHA as `NN7_X1`; other NN7 files are model variants. Rapfi SSE/AVX2/AVX-VNNI/AVX512 and Windows/macOS files are distribution variants, not new engine identities. The host advertises AVX2, not AVX512 or AVX-VNNI.

| External route | Native lanes | Current evidence and limits |
|---|---|---|
| Stockfish16 | chess, chess960 | Executable and both actual rule lanes exercised; UCI Chess960 is explicit. |
| GNU Go3.8 | go5_cn; go9/13/19_cn and _jp | Actual searched games; 12 larger-board games reached ply caps. GNU adjudication and native score disagreement must remain explicit. Korean-rule equivalence remains unresolved. |
| Rapfi search, selected Linux AVX2 | gomoku9, gomoku15_free, gomoku15_std, gomoku15_renju, rapfi15 | Five route/lane configurations, actual searched games. Omok/Caro contracts remain unmatched. |
| Pascal Pons Connect4 | gravity_connect4 | Solver plus7×6 book; actual decisions and independent OpenSpiel terminal checks. |
| MoHex2.0.CMake | hex5, no swap | Asset and protocol available, but all four153 complete-game attempts crashed. Not currently validated as a completing route. |
| OpenSpiel2.0.2 | tictactoe decision route | Actual TTT search decisions; also an independent referee for TTT/Connect4/Hex. Referee use is not another engine opponent. |
| NN7_X1 policy | gomoku7, native win4 | Actual policy-only decisions, no opponent search. Four checkpoint assets do not create four independent engines. |
| Rapfi NNUE bridge policy | rapfi15 freestyle | Actual policy-only decisions; shares Rapfi lineage/model family with searched route. Count as a distinct protocol route, not a ninth independent engine. |

This yields 8 protocol routes, 19 route/lane configurations, and 18 unique covered native lanes. It does not imply 8 independent engine codebases: Rapfi search and Rapfi NNUE are related. With two colors and two arms, the inherited panel is76 games. Five native lanes lack a rule-matched searched external comparator: Korean Go9/13/19, Omok, Caro. Gomoku7 is separately covered by NN7 because available Rapfi assumes win5 and native Gomoku7 uses win4.

Fresh bounded lookup of known engine names on PATH found none. A bounded walk of the two existing engine asset roots found distribution files already represented above and no additional distinct engine. This is a scoped inventory, not an exhaustive scan of the entire machine. Complete asset paths, hashes, modes, aliases, and the native lane list are in `ENGINE_ROUTES154.json`.

## 4. Literature-supported proposal space

The user-selected Exa and SciSpace were both used. External queries were restricted to public research terms. An initial Exa request containing project context was automatically rejected; it was not executed, and the successful retry removed all private project context. Primary full text was read for the papers below. SciSpace extraction honestly reported where it only had abstracts and did not support exact equations; the primary texts resolve that limitation.

These are mathematical/computational models, not proof that a biological brain implements the proposed154 code. Their transfer to exact MCTS below is a local algorithmic derivation. Approximate neural memory contents, imported historical visit counts, noisy Q values, or stale evaluator values are excluded from the exact-memory route.

### A. Event-boundary selective consolidation

**Source.** Lu, Hasson & Norman, *A neural network model of when to retrieve and encode episodic memories*, eLife11:e74445 (2022), [DOI10.7554/eLife.74445](https://doi.org/10.7554/eLife.74445), [primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9000961/), [SciSpace](https://scispace.com/papers/a-neural-network-model-of-when-to-retrieve-and-encode-2xgoagnv). Their model learned uncertainty-sensitive retrieval. Encoding-at-event-end versus additional mid-event encoding was a configured intervention, not a learned encoding policy. More snapshots could hurt their approximate associative retrieval through irrelevant-memory interference.

**New154 adaptation, priority1.** Separate per-search provisional observation storage from durable journal admission. At search completion, only move the static evaluator payloads of histories inside a declared retention set into the next-search journal. A first cheap policy retains the chosen continuation branch plus a small explicitly budgeted repeated-root set. The retention set uses current owned observations and the chosen action, never future-game information. Exact histories, rule/model identities, ordered policies, and factual evaluations are unchanged. Nodes outside the retained set are evaluated normally when demanded later.

For observed records O, selected set S, acquisition costs a_i, future compatible hit counts H_i, and per-hit saving d_i, the incremental expected CPU saving is `sum_{i in S} E[H_i d_i] - sum_{i in S} a_i - selection_cost - future_lookup_maintenance`. Comparing two retention sets must also account for their differing queries and evictions. The formula is a local accounting identity under additive costs, not a theorem from Lu et al.

**Difference from153.** C04 journals observations immediately; R01 defers acquisition based on recurrence counts. This mutation makes the admission unit a completed search event and uses the now-known continuation decision before durable payload ownership. It must avoid reintroducing a retirement BFS: maintain a bounded vector of observed IDs/owned payload handles as they arise, then move selected static payloads. Any provisional history or payload copy is charged. A proposal that already cloned all payloads before selecting them does not obtain the intended acquisition saving.

**Falsifiers.** Paired fixed-logical traces differ; capture has a hidden BFS; selection/copy cost exceeds saved work; repeated-root scenarios lose enough reuse to worsen complete CPU; retained bytes exceed cap. Test forward continuation and repeat-root separately, including changed model epoch. Start with deterministic selection before training a gate.

### B. Competitive admission with the cost of the evicted memory

**Source.** Jones, Snyder & Ching, *Heterogeneous forgetting rates and greedy allocation in slot-based memory networks promotes signal retention*, Neural Computation36(5):1022–1040 (2024), [DOI10.1162/neco_a_01655](https://doi.org/10.1162/neco_a_01655), [primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11045047/), [SciSpace](https://scispace.com/papers/heterogeneous-forgetting-rates-and-greedy-allocation-in-slot-36hk1n7bo2). The paper studies a finite linear slot network `dx/dt=A x+B(t)u`, stable autonomous decay, and an instantaneous objective `lambda_e ||C x+ - beta||² + lambda_f ||x+ - x||²`. For fixed decoder and positive regularization its optimal update is `Delta x=lambda_e (lambda_f I+lambda_e C^T C)^(-1) C^T(beta-Cx)`. The inverse exists because lambda_f>0; it does not need an unsupported claim that d<N alone makes C^T C invertible. Heterogeneous decay benefits were simulated in this abstract model. Dense matrix routing is not a suitable per-node MCTS implementation.

**New154 adaptation, priority2.** Before admitting a new exact record into a full bounded journal, compare its predicted future net saving with the future saving displaced by a specific victim. With positive, still-avoidable write cost w_i and erase cost e_j, replace j by i only if `LCB(V_i) - UCB(V_j) > w_i + e_j + decision_cost`. Here V is future net serving saving under the same horizon/context, not cumulative past profit. Previously paid acquisition is sunk and cannot be charged again. For unequal record sizes, use the actual set of victims needed to make space: replace the single V_j by their sum and include shared costs exactly once. Retain an explicit hard byte cap.

**Difference from153.** A signed own-benefit gate (C03/R04), rent-then-retain recurrence threshold (R01), or global byte-time price (R09) can admit an item with positive own value while evicting a more valuable item. The concrete new decision compares the incremental replacement with its victim. Use a fixed small candidate-victim set or a maintenance-paid queue, not a sort/scan of the full journal per observation. Two fixed retention cohorts can expose different demand timescales, but the proposal's novelty is the eviction externality, not another EMA.

**Evidence limits and tests.** Bounds require calibrated data; without certified confidence bounds these are heuristic estimates and cannot guarantee positive savings. A two-item case with V_i>0 but V_i<V_j must reject replacement; a context change must not freeze a once-profitable victim forever. Measure all decisions, evictions, occupancy, and complete CPU on phase-changing demand. Preserve exact fallback and zero stale hits. This is a proposed exact-payload cache policy, not the neural slot model itself.

### C. Small categorical resource allocator between searches

**Source.** Patel, Acerbi & Pouget, *Dynamic Allocation of Limited Memory Resources in Reinforcement Learning*, NeurIPS2020, [primary proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2020/file/c4fac8fb3c9e17a2f4553a001f631975-Paper.pdf), [SciSpace](https://scispace.com/papers/dynamic-allocation-of-limited-memory-resources-in-34cwhfikld). Their normative objective maximizes discounted return minus lambda times KL cost of a precise Gaussian Q-value memory relative to a broad base distribution. Memory precision is optimized with sampled policy gradients; agents use noisy memory samples for actions. Their resource update is between trials in the evaluated setup. These noisy value semantics cannot be adopted as exact memoization.

**New154 adaptation, priority3/reserve.** Allocate only exact-memory resources. A tiny categorical controller selects among predeclared journal quota profiles at the beginning of a search, for example off / continuation-only / bounded mixed retention. Its context contains only observable game/rule/model identity and past demand/cost summaries. During calibration, let a profile a be drawn with pi_theta(a|c), and let R be minus the measured complete fixed-logical CPU cost, scaled by a fixed lane-specific calibration constant. A baseline depending on context but not sampled action gives the standard score-function update `theta <- theta + eta (R-b(c)) grad log pi_theta(a|c)`; a fixed KL-to-prior regularizer can discourage premature collapse. It is one small update per completed search, not a learned controller on every node. Freeze theta for held-out timing and games; retain a frozen-profile ablation. Initial quota profiles, positive exploration support, scales, update schedule, and held-out separation must be frozen before execution.

**Difference from153.** This selects an executable memory capacity/admission action for the next search and learns its complete CPU payoff. It is not the153 research-level candidate-weight ledger, the already proposed gradient replay policy, or noisy Q reuse. The fixed-logical condition is essential while learning CPU economy: physical reinvestment intentionally changes work and cannot be treated as the same policy-gradient reward experiment.

**Falsifiers and limits.** A controller can choose no memory because baseline evaluation is cheap; that is a valid negative result. Net savings must include controller inference/update/exploration and initialization. Selection based on a hidden harness label such as future repeat_root/forward_descendant is invalid. Scalar reward attribution is noisy and nonstationary, so no convergence guarantee follows for this workload. Do not call this candidate tested or trained until it has actual profile decisions and receipt-backed updates. Use only if A/B yield useful cost diversity; otherwise its overhead is avoidable.

### Deliberately excluded relabelings

Simple gain×need replay (Mattar & Daw2018, [primary](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/)) overlaps153's cost-aware replay and joint-benefit proposals. Simple hazard-based forgetting (Brea, Urbanczik & Senn2014, [primary](https://pmc.ncbi.nlm.nih.gov/articles/PMC4046926/)) overlaps153's explicit epoch-hazard retention law. Another single exponential eligibility trace, hysteresis gate, or global byte price is not new merely because it receives a neuroscience citation. Lossy semantic compression is incompatible with trusting an exact evaluator payload; it would need a distinct revalidation route, not silent approximation.

## 5. Recommended bounded next action

For the new memory implementation, A is the cheapest structural admission experiment and B is the most direct capacity-aware extension. Keep C as an explicit reserve unless the simpler profiles exhibit enough real CPU differences to justify adapting them. This survey recommends no broad engine install or larger benchmark. Preserve all153 raw negatives and compare new actual results under new source/plan/binary identities. After R10, a two-prefix MoHex diagnostic and the declared four real matches resolve its concrete execution risk; snapshot its missing share data when preparing154 backup.
