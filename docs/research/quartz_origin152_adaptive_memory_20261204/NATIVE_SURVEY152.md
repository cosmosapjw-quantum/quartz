# Origin152 native integration survey and R9 handoff

Status: SOURCE_INSPECTED / RUNTIME_INVENTORIED. This is a bounded R1–R4 native survey plus prospective coding handoff, not an implementation or new benchmark result. No build, search game, teacher generation, fit, or external match ran. Only this file and INVENTORY152.json were written by this worker.

Skill context used: PhysMath Research Loop 1.3.0; SKILL.md; references/POLICY_INTEGRATION.md; references/THEORY_LOOP.md R1–R4 and prospective R9 contract; references/SUBAGENT_MODE.md. Parent delegated this one bounded investigation; no recursive delegation. ROOT/AGENTS.md was read. All Python commands used ROOT/venv/bin/python.

ROOT = /home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_20261204
RUN = /home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_run_20261204
Source base = 58a044e2588a81ae21e9c52a808b80a93ad117ea.
Observed initial HEAD = a4cf4ae058dbe13625db0a9c5a1e584ee2d47b27; parent confirmed this is expected P00. INVENTORY152.json records its own observation time and current source/file SHA256s. Source reference line numbers below refer to the inspected files, before any C-stage changes.

## 1. Decision and terminology

The implementable bounded construction is a session-owned STM/LTM store of **owned expanded-node topology**. At a search boundary, select and retain actual expanded nodes and their materialized child relationships, then release the old live engine/TT. Subsequent search at an exact retained history rehydrates that topology into a new owned arena. The parent selected **budget retirement of an arena at end of search**, including unselected branches, as the first intervention. This is not existing logical proof pruning or edge masking; call it arena retirement.

A later actual move, including an opponent's unexpected move, can retrieve an off-path descendant that was retired with the old arena. A laboratory repeat-root/reopen-history sequence can separately demonstrate resurrection and union of compatible expansions. It is unnecessary to change the hot selection algorithm to prove this mechanism.

Live empirical N/W/M2 must start at zero after rehydration. Preserve the old values only as historical acquisition provenance and selection features. This gives a clear structural-reuse experiment without treating old visits as new independent evidence. The first claim is implementation of retained structure and measured avoided evaluator work; playing-strength or overall CPU benefit remains unresolved until measured.

The intervention is distinguishable from a NN result cache by requiring retained **multi-level topology**, child links, and descendants to be physically recreated, with node/edge restoration receipts. A flat map from features to prior/value does not satisfy that requirement. The ordinary TT remains a within-live-arena allocation/lookup mechanism and must have its own counters.

## 2. Exact existing seams

| Source | Observed behavior | Consequence |
|---|---|---|
| src/mcts/state151.rs:41–50 | Session owns G, lane, config, complete typed history, version, metadata/wire callbacks; StateApi::search takes &self | There is no owned persistent MCTS or memory store |
| state151.rs:60–80 | resolve validates packed move, policy coordinate, display and wire jointly against legal native moves | Reuse this action contract; policy_idx alone is unsafe for Chess960 aliases |
| state151.rs:91–119 | receipt includes full config/history, current player, hash/tt_hash, encoder revision, optional raw planes/x256 | Good wire basis; FNV digest is explicitly only a noncryptographic index |
| state151.rs:161–257 | search constructs a fresh MctsEngine per request; model loaded per search; same-root engine then drops | Add an optional --state152 endpoint; preserve --state151 behavior |
| src/main.rs:884 | --state151 dispatch | One extra --state152 dispatch is sufficient |
| src/mcts/mod.rs:371–398 | MctsEngine owns root_state, root pointer, evaluator, Arc<TT>, counters, config | Capsules cannot outlive engine merely by copying root pointers |
| mod.rs:603–686 | new constructs TT and expands/evaluates root immediately | Add a small unexpanded-constructor seam for restoration before root evaluation |
| mod.rs:1044–1147 | run resets telemetry; fixed-budget fast path compares absolute root visits | With zero restored live counters normal cap remains valid; any later nonzero reuse requires delta budget |
| mod.rs:1953–1977 | advance_root promotes a child and keeps the same TT | Existing subtree reuse is not arena retirement or bounded LTM |
| mod.rs:1979–2002 | replace_root_state rebuilds; action-index advance can conflate aliases | Use typed Move, not apply_action_idx_root, at the new endpoint |
| src/mcts/node.rs:67–126 | ArenaRef is a Copy non-owning pointer, no refcount | Never put bare ArenaRefs in memory after old TT drop |
| node.rs:223–235,373–443 | Edges expose move/child/prior/N/W/M2; nodes expose candidates, materialized edges, terminal marker and empirical totals | Snapshot owned copies before retirement |
| node.rs:547–563 | edge_snapshot supplies edge statistics and pointers | Traverse immediately while old arena is alive; convert pointers into owned capsule indices/paths |
| src/mcts/expand.rs:82–95,190–201 | expand_with_result and materialize_edges already publish native candidates and child nodes | Rehydrate through these APIs rather than adding unsafe slab code |
| src/mcts/tt.rs:176–191 | Every TT eagerly creates 256 buckets, each with 64 KiB initial Bump capacity, plus 256K slots (4 MiB) | One full TT per capsule is inappropriate; store compact owned payloads |
| tt.rs:519–533 | Slot eviction leaves the displaced arena object allocated | TT slot count is not retained-memory byte usage |
| tt.rs:595–600,885–887 | tt_enabled=false allocates leak_node() and reports TT size 0 | Do not use this existing switch as a bounded owned-tree implementation |
| tt.rs:757–801 | Existing allocator owns the edge slabs | Rehydrate a fresh generation then drop old generation; account temporary coexistence peak |

TreeNode in the task corresponds to the actual MctsNode type, not a separate TreeNode/Arena public API.

### Required local identity treatment

The endpoint already retains full typed history, but that does not by itself make every native TT key an evaluator-history identity. GameState::tt_hash defaults to hash() (src/game.rs:96–104); identity127 defaults to None; only scoped Gomoku implements the opt-in identity127. Go and Chess override tt_hash for rule state, but neither should be promoted into a generic full-transcript/encoder proof.

Capsule admission and lookup must compare the full canonical rule/config/origin plus packed typed transcript, side to move, encoder revision, model bytes identity and evaluator contract, not just hash or x256. A compact process-local integer can index this identity, but exact records remain authoritative.

For deep rehydration, a small local History152<G> wrapper is a concrete way to keep transient TT identity exact without changing game rules or legacy search. It delegates legal moves, transitions, encoding, terminal/outcome and move mapping to G; assigns an interned integer to each exact (parent identity, packed move) extension; and returns a collision-free-per-registry mixed integer as tt_hash. Registry equality compares complete exact extension keys; checked integer exhaustion fails explicitly. Begin the registry from canonical session config plus full existing history. The wrapper's identity127 remains None so the unrelated scoped packed Gomoku identity is not reinterpreted. Snapshot paths are independent of temporary registry integers and replay into the next generation.

The wrapper/interner is an implementation option, not an already verified feature. If omitted, the implementation must demonstrate equivalently strict capture/rehydration identity and reject aliases. A root-key guard alone is insufficient to claim that imported deep nodes are history exact.

## 3. Capsule, merge and epoch contract

An owned capsule needs only fields consumed by the selected experiment:

- Capsule identity, creation/search event, full root rule/config/origin and typed history.
- Exact path from capsule root to each expanded node; complete typed candidate moves with priors in native order; materialized child paths/relationships; native terminal evidence.
- Side-to-move and encoder revision; evaluator kind/contract, model SHA256 and epoch; live-generation source and source operation.
- Historical node/edge N/W/M2 in a separate acquisition/provenance record. They are never restored into live counters in the first152 construction.
- Retention age, retrieval count, measured capture/retrieve cost, exact owned payload and allocation accounting sufficient for STM/LTM admission.
- Child-topology completeness marker. Unexpanded leaves are allowed; an omitted branch must not be advertised as a stored expanded node.

A single native capsule can own G at its root plus typed relative paths, rather than cloning full G at every node. Replaying those paths supplies native rule states during rehydration. This retains Go/chess rule state through the original initial configuration and full history.

Structural merge is exact union by full history and evaluator epoch. Compatible duplicates are idempotent. Identical expanded histories must have the same legal typed set and prior provenance; discrepant payloads become an explicit conflict/quarantine event, never an average of incompatible priors. Union adds previously absent expansions/descendant links; it does not add old visit counts. A merge counter must reflect a positive structural change separately from a duplicate hit.

Stale evaluator epochs may remain in LTM as quarantined owned data. They can be inspected, evicted, or explicitly re-evaluated under the current epoch at paid cost. They do not seed live neural priors under a new model. A branch operation copies or references a quarantined capsule as historical input while creating new current-epoch work; a schema label alone does not constitute branching.

Exact facts are distinct from empirical observations. MctsNode::terminal_value is not always literal native terminal: TT's decided_leaf meta mode may mark a nonterminal state as solved (tt.rs:296–304). The simplest capture rule is to restore terminal values only when replayed G::is_terminal and G::outcome agree. Any imported nonterminal proof fact needs its actual native witness/proof receipt or a paid revalidation. Never infer exactness from neural value, visit mean, or a stored scalar.

Value convention: node/evaluator values belong to that node's current player. If transporting a child value for a parent decision use v_parent = current_player(parent) * current_player(child) * v_child. Do not assume every generalized transition switches players. This agrees with corrected state151 certify/prove logic.

## 4. Proposed state152 wire contract for the parent harness

Keep open / inspect / step / search / certify / close and typed descriptors compatible with state151. Add capability schema quartz_state152_v1 and the declared memory modes. Parent owns experiment allocation, data splits and metric analysis; native owns typed rules, owned capsules, restore mechanics, identity checks and physical evaluator receipts.

Suggested search request additions:

- memory_mode: cold | store_only | stm | adaptive.
- memory_budget: explicit STM/LTM byte and capsule caps, retention parameters, optional controller decision inputs.
- evaluator_epoch: model SHA256 plus evaluator/encoder contract; native verifies supplied bytes identity.
- memory_action only when a laboratory fixture explicitly asks for retire/retrieve/branch/evict; ordinary play retires after search and automatically considers exact current history.

Native search receipts should carry:

1. Common typed state/version, requested cap, actual iterations, physical evaluator calls, selected typed action/policy, root value convention, and model identity.
2. Eligible capsule count; retrieved, duplicate, miss, rejected identity, stale epoch and quarantine counts.
3. Retired/restored expanded nodes and edges; restored descendant maximum depth; positive structural-union count; retired off-path branch count and whether current retrieval comes from that branch.
4. Initial live N/W/M2 all zero, historical counts retained separately, fresh backed-up samples, and final live statistics.
5. Capsule payload/capacity bytes, STM/LTM entry counts, generation/interner bytes, arena allocation/reservation if available, process RSS/HWM, and peak old+new-generation overlap.
6. Capture, lookup, validation, rehydration, controller and search CPU/wall subclocks; total operation/process cost remains authoritative. Subclocks are nested, not additive twice.
7. Deterministic event IDs and source capsule IDs so repeat retrieval cannot receive duplicate scientific credit.

For an arbitrary past history, the laboratory harness should use open with that exact history and an explicitly shared memory namespace owned by the test session/group. Do not implement unsafe state replacement or silently erase game history. Ordinary step advances a session by one validated typed action.

Memory controls must be genuine: cold neither retains nor restores; store_only pays identical capture/storage logic but never restores; stm uses a fixed bounded short store; adaptive performs observed admission/promotion/eviction decisions across STM/LTM. Empty stores and zero-cap modes should reduce to cold decisions under identical search/evaluator settings. If retention policy never selects a different action from a fixed FIFO in the executed panel, report that fact instead of claiming demonstrated adaptation.

## 5. Finite RED/acceptance fixtures

The following are proposed behavioral tests; none ran in this survey.

A. **Off-path resurrection after engine destruction.** Use a short TicTacToe or Gomoku7 history and a deterministic counting evaluator. Search enough to expand a child and grandchild on a branch other than the selected move. Capture/retire the actual topology, drop the full original engine, then reopen exactly that branch history and retrieve. Require at least one restored expanded descendant/edge, a different live generation, zero live counters initially, and no physical evaluation for already restored expansions. Cold/store_only must lack those restored descendants. A flat prior/value cache cannot satisfy this assertion.

B. **Exact structural union.** Two independent search events from the exact same root/epoch cover different descendants. Union increases expanded topology; importing the same capsule twice makes no further change. N/W/M2 remain zero until fresh search. Repeated source event IDs get no repeated acquisition credit.

C. **Identity rejection.** Same displayed board but different history, Go rule/komi, Chess origin/castling right, Chess960 typed alias, side-to-move, encoder revision or model epoch must be rejected or quarantined before mutation. Native151's Chess960 FEN fixture at state151.rs:371–382 already supplies same-display/same-policy distinct moves.

D. **Terminal perspective and fact separation.** Use existing losing second-pass Go fixture (state151.rs:353–369), normal TicTacToe terminal, and gravity/Hex terminal histories. Neural/empirical payload does not fill exact proof fields. A nonterminal proof marker is not silently treated as raw terminal.

E. **Bound/cost observability.** Tiny explicit STM/LTM caps force observed eviction and later miss. Actual owned bytes remain within the declared store cap; live-engine and temporary-generation costs are reported separately. Query timing includes capture/restore/model loading. Reset-live-count construction makes fixed cap a fresh-sample budget.

A minimal first integration gate is A+B+C plus all23 open/typed-step/search smoke; D reuses selected existing current-behavior regressions. The full play/learning campaign is subsequent experimental work, not needed to define successful compilation or mechanical restoration.

## 6. Training and arena seams

The small actual neural network is already implemented: src/mcts/hetero139_nn.rs is QZ139MLP with D256 -> ReLU H32 -> policy logits(n_actions) and tanh scalar value. It hashes native raw planes into256 signed features. For typed moves sharing one policy_idx, native inference divides that coordinate's probability mass across those aliases (lines84–96); training must sum typed target mass into the common coordinate, never choose an alias by index.

The matching Python Net and binary serializer are at docs/research/quartz_origin149_decision_learning_20261204/model149.py:79–96. scripts/p2/learning151.py supplies tensors_native/root_loss and actual Torch-gradient update helpers. Extract/reuse the narrow class/serializer/loss logic in a new152 harness; importing old orchestration modules can drag historical paths/branch guards.

Important distinction: train151.py is a real 138-fit/23-lane prior experiment, but it obtains historical150 roots and revalidated auxiliary rows. Rerunning it would not produce fresh adaptive-memory teacher data. common151.py hardcodes old RUN, branch and immutable source guards. Do not execute or mutate that historical driver.

Fresh152 pipeline for all23 settings:

1. Freeze new exact typed opening histories and train/heldout/play family allocation before teacher queries. Register rule/config/origin and model SHA; memory namespace must not cross heldout boundaries.
2. At every teacher state use state152 inspect(include_features=true), then search under the specified memory arm and identical starting SmallNet. Save raw typed policy, side-to-move root value, exact proof if any, feature encoder, full history and complete costs. Repeated state/capsule use is not a new independent game family.
3. Build tensors by aggregating policy_idx aliases. Fit one separate H32 SmallNet per native setting with actual backward/optimizer updates. Matched arms use the same initialized parameters/update budget; save initial/final model hashes, parameter delta and loss/fit clocks. Fixed final checkpoint selection avoids play-driven tuning.
4. Run fresh post-fit play through state152 with heldout opening families, swapped colors, matched search budgets, clearly specified memory lifecycle and model epochs. Verify the model actually loaded by every move receipt equals the newly fit model hash.
5. Keep search-only intervention effects separate from learned-weight effects: frozen-model cold vs memory tests mechanism; newly fit-model games under a common search controller test learning; a further combined arm can be reported distinctly.

--hetero150 LANE arena MODEL_DIR has an arena-only fresh seed override QUARTZ151_ARENA_SEEDS, but its search uses the fixed B16 path (hetero149.rs:3174–3200). It can compare new weights under historical search, but cannot alone test state152 adaptive memory. A new parent-driven typed arena harness is the direct seam. All23 lane definitions and default settings are at state151.rs:18–22 and new_session:271–314.

Inventory observed 138 historical151 SmallNet files across23 settings and six historical151 NN7 Torch checkpoints. They remain immutable sources/comparators, not new152 outcomes.

### NN7 route

NN7 is a separate real Torch AlphaZeroNet pipeline for gomoku7 win4, not the H32 SmallNet or a cross-game model. scripts/p2/exit_train.py:23–38 uses Gomoku7 and the explicit engine_nohistory_all8 17-plane encoding. nn7_151.py contains actual teacher, fit and post-play wiring; its fit CLI uses exit_train.py with 48 steps, batch64, lr0.001, one thread and declared seed/sampler. p2bench.Side and its native Torch server client are separate from --state151.

The parent chose all23 SmallNet as the sufficient new152 neural route. Preserve NN7 as a separate available specialized comparison; do not label old NN7 training as fresh152 learning or fabricate transferred capsule/model compatibility. Adding152 memory to that Torch server is additional native integration scope and is not necessary for the first all23 SmallNet experiment.

## 7. External and runtime inventory

INVENTORY152.json records SHA256 and byte sizes for the historical registry assets, all present Rapfi release variants/weights, bridge sources/binary, old Rapfi09–12 native target binaries, selected source files, and all23 base SmallNet headers. All historical asset-registry hashes checked in this survey matched. This verifies file identity, not a fresh successful protocol/game run.

Observed selected runtime: Python3.12.13; ROOT/venv points to quartz_p2_env_20261201; Torch2.11.0+cpu; NumPy2.5.5; CUDA unavailable, zero devices, no nvidia-smi or /dev/nvidia*. CPU is Ryzen9 5900X/24 logical CPUs; /proc reports about31.25GiB RAM, about10GiB available at sampling; free disk about95.8GiB. Repository AGENTS hardware prose describes a GPU/cu128 environment, but that is not the currently observed selected interpreter/device surface. No matching active game/training/engine process appeared in the filtered sample.

Available families and applicability:

| Family/route | Verified asset/source | Applicable declared lane |
|---|---|---|
| Stockfish | unpacked usr/games/stockfish, registry bytes matched; Debian asset names version16 | chess and chess960 through UCI/typed wire |
| GNU Go | unpacked usr/games/gnugo, registry bytes matched; Debian asset names3.8 | Chinese/Japanese Go sizes5/9/13/19 as declared; no Korean equivalence |
| Rapfi release | pbrain-rapfi-linux-clang-avx2 plus SSE/AVX-VNNI/AVX512/AVX512VNNI builds and Windows/macOS files | Gomoku9 win5; freestyle15/standard15/renju15; CPU build variants are not separate scientific families |
| Rapfi evaluator bridge | rapfi_250615_quartz_bridge_build_20261125/pbrain-rapfi; source handshake verified | shared mix9svq freestyle15 neural evaluator only |
| Pons | c4solver and 7x6_small.book | gravity_connect4, preserves actual history/book identity |
| MoHex | mohex-build/src/mohex/mohex | hex5 no swap |
| OpenSpiel | open-spiel2.0.2 in separate assets venv/site-packages | TicTacToe exact minimax; C4/Hex independent rule checks |
| NN7 Torch | four registered historical source models plus six151 fitted checkpoints | Gomoku7 connect-four only |
| Native SmallNet | QZ139MLP model header verified per lane | all23 |

Rapfi release contains freestyle, standard and black/white Renju NNUE weight files plus fallback model210901.bin; all are recorded. The standalone --quartz-eval bridge explicitly says freestyle15 and accepts one225-cell board; it is not a general renju/standard/history bridge. The historic quartz_rapfi09/10/11/12 mcts_demo binaries are recorded as historical adapters, not assumed152 compatible. No KataGo was located in the bounded known asset roots; no system-wide absence claim was made.

external151.py is a reusable protocol source: Native typed wrapper:74–102; GTP:123–181; Fish:182–193; Rapfi:194–213; Pons:214 onward; OpenSpiel:230–250. It has17 mapped external native settings, plus six absent/unresolved contracts: gomoku7 win4 vs Rapfi win5, Omok, Caro, and three Korean-Go settings. Keep those rows visible; do not invent rule substitutions. Gomoku7 still has the separate NN7 native opponent route.

The old external harness freezes B1507 SmallNets and --state151; it must be parameterized/copied for fresh152 binary/model/controller identities. GNU Go final_score is an engine judgment with preserved dead/alive/seki and native score/board diagnostics, not an exact oracle. External engines use heterogeneous budgets; report whole elapsed/CPU costs rather than claiming equal-compute opponents.

## 8. Cost and ownership handoff

Parent Python owns: new152 manifests/opening splits, STM/LTM policy specification or request actions, experiment arms, teacher/fit/play/external wrappers, process supervision/timeouts, grouping statistics and raw outcome accounting. Native module owner owns: exact state transitions, node export/import, capsule store lifecycle, identity/epoch checks, fresh-live-counter semantics, native clock and memory receipts.

Use process CPU accounting for native and wrapper plus reaped child CPU for bridge/external subprocesses. Native per-operation/model/search/capture clocks are nested subsets; do not sum them again into process total. Include generation construction and destruction, history replay, validation, index maintenance, serialization, all model loads, training and external engine costs. For timeout, keep incomplete in-flight NN count unknown rather than reconstructing a fake final receipt.

Store byte caps cover capsule payloads and their allocated capacities. They do not cover live TT reservation, interner, wrapper, Torch or external processes unless explicitly included. Report each plus process-tree peak RSS/HWM. The existing 4MiB TT slots and ~16MiB initial arena reservation matter even at tiny search budgets. Metrics must distinguish payload bytes, allocated bytes/reservation, and observed RSS. An NN-call reduction is not a CPU or memory win by definition.

## 9. Manageable source scope and remaining obligation

Recommended native production scope after parent R10 authorization:

- New src/mcts/memory152.rs: owned capsules, exact history helper/interner if selected, store/merge/epoch logic, export/rehydrate, narrow behavioral tests.
- New src/mcts/state152.rs: same23 typed state/session rules and compatible wire, memory modes and clocks; share narrow helpers only if that does not alter151 semantics.
- Small src/mcts/mod.rs change: module declaration and unexpanded-constructor factor usable by memory152.
- Small src/main.rs change: --state152 entry.
- Optional narrow src/mcts/tt.rs allocation snapshot method, only if native allocator metrics are needed beyond process RSS/capsule bytes. Do not change slot eviction/selection concurrency as part of this experiment.

This is roughly a few hundred lines for the store/import core plus endpoint code comparable to the existing407-line state151 file; exact LOC and feasibility remain to be proven by implementation. A separate history wrapper adds a modest trait-forwarding/interner implementation. No wholesale MCTS/TT rewrite or general proof130 port is required.

proof130.rs:183–193 stores exact Gomoku7 certificates in Memory131, with symmetry aliases and rule quotient scoped to no repetition/swap; proof130_graph133.rs:10–39 prunes that fact store by board containment. Those are **not retained empirical expansion subtrees**, and their monotonic containment test does not apply generically to Go/Chess. Reuse the distinction between exact facts and empirical N/W, not its scoped key or pruning test.

Stop boundary reached: source/runtimes inventoried; API and behavioral-red handoff produced; no code/build/game/fit claimed. Next concrete native action is parent-approved C-stage construction of the new endpoint and owned-capsule importer, followed by the falsifying fixture A, before any benchmark campaign.

## 10. Final theory caveat and resource ceiling

Eager rehydration of expanded descendants with zero live N/W can change traversal depth and the selected policy at a fixed iteration cap. That is a legitimate distinct search arm, not trajectory equivalence to cold search. Telemetry must separate restored expansion consumption, fresh physical neural evaluations, completed iterations and empirical backups. No equal-policy guarantee is admitted. Lazy first-touch replay is an optional different construction and is not required for this first implementation. The capsule payload survives full old-engine drop as owned data, with no per-capsule TT retention.

Parent execution ceiling based on the observed ~10GiB available RAM: new-run target directory, compile jobs2, experiment workers2–4; old151 binary/data remain immutable. This survey ran no compiler or experiment worker. Current-task proof/status: source contracts inspected; capsule lifetime/rehydration, identity safety, controller adaptation and benefit remain implementation/test obligations.

## 11. Frozen v1 API preparation after R05 (no implementation yet)

Parent accepted the following protocol preparation after reading THEORY152.md and canonical MUTATIONS152.json. Production edits/builds remain gated on the parent's R10/C04 GO. Native151 remains untouched.

Launch: RUN/mcts_demo152 --state152. JSON-lines commands open/inspect/step/search/certify/close retain151 forms. Add schema quartz_state152_v1. Open accepts optional memory_limits, default max_expanded_records128, max_store_bytes2097152, stm_records64, ltm_records64, capture_limit64, restore_limit32. Caps cover all owned record/history/policy/topology payloads and unique retained evaluator bytes; live arenas, temporary restore overlap and indexing are reported separately. Per-session memory is isolated; the primary teacher harness will keep baseline/adaptive sessions separate and step the same frozen typed histories.

Search request:
```json
{"cmd":"search","session_id":1,"state_version":4,"arm":"adaptive","iters":16,"seed":152,"model_path":"/absolute/current.bin"}
```

Arms are baseline, store_only, stm, adaptive. baseline is cold same152 search; store_only captures and pays storage but never retrieves; stm retrieves fixed bounded STM; adaptive permits STM/LTM lifecycle decisions. All share the exact native search/evaluator and History152 representation. No historical151 outcome is relabeled as152.

Budget: iters is the cap on current work tokens, where revalidation_forwards + actual MCTS iterations <= iters. Root construction may add at most one physical forward. Stale nonroot revalidation has limit <=max(1,iters//4), and tiny caps preserve an ordinary-iteration allowance. Root revalidation is counted in root_evaluator_calls and memory.revalidated_nodes, not charged again as a nonroot token. Thus evaluator_calls = root_evaluator_calls + revalidation_forwards + iteration_evaluator_calls, with total physical calls <= iters+1. Expose actual inequalities/values rather than claiming every iteration requires an NN call.

Search fields frozen for Python consumers:
- requested_iters, iterations, root_visits_delta, evaluator_calls, root_evaluator_calls, revalidation_forwards, work_tokens_used.
- chosen is the typed descriptor. policy has move_id, policy_idx, prob, visits, where visits are fresh current-search edge counts only.
- policy_target_type and fallback_type explicitly identify zero-fresh-count use of a validated current-epoch prior; terminal policy is empty. No historical count is a fallback sample.
- root_value plus value_target_type distinguish fresh_backup_mean, current_epoch_leaf_value and native_terminal_exact; value perspective is current player at the queried state.
- model_path, model_bytes, model_digest, model_digest_kind=fnv1a64_noncryptographic_bytes_index, encoder_revision, evaluator_contract. Model digest is recomputed from actual loaded bytes every request. Native epoch equality checks complete bytes and encoder/architecture contract; parent SHA256 registry remains the file provenance anchor.
- n_actions is exact native policy-space size and appears in both inspect and search. inspect(include_features=true) returns x256 and raw_planes plus full typed history/config/side/terminal/legal descriptors.
- search.memory contains eligible/miss/duplicate/stale/reject counts, epoch_forks, revalidated_nodes, stale_evaluator_hits(0), retired/restored nodes/edges and depth, structural-union deltas, off-path identity, initial live N/W/M2=0, tier occupancy/bytes and phase clocks. Total operation_process_cpu_ns and operation_wall_ns remain authoritative nested-clock envelopes.

Actual weight-change fixture: on one session, search using init.bin, retain real expanded topology, perform a real small-NN optimizer update, then search using final.bin. Different model bytes require an evaluator fork with stale_evaluator_hits=0, observed revalidated_nodes>0, no inherited live counts, preserved rule/typed structure, and current payload provenance. Merely changing a caller epoch label is not this fixture.

Optional explicitly diagnostic lifecycle command/fixture: prefix search materializes a branch; soft-retire that actual branch into owned storage; rebuild a fresh same-root active arena that excludes the branch edge; release the source arena; change declared wake context/budget; reattach the retained typed cut in another fresh arena; run actual MCTS and observe new traversals on that edge. Record source/retired/reattached IDs, phase generation IDs, active-edge absence during dormancy, zero initial live counts, restored descendants and postwake fresh visits. If the target branch was never expanded, or never receives new visits, the fixture is not successful. This diagnostic is distinct from default whole-arena budget retirement and does not claim eager/cold policy equivalence.

Learner interface freeze sent to /root/learning152. Its native teacher pairs use independent persistent sessions, predetermined typed openings, policy_idx mass aggregation, and full process-cost measurements. No source code was edited for this API preparation.
