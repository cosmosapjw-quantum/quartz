# Origin152 fresh native learning and play plan

Status: PREPARATION COMPLETE; teacher generation, fitting, epoch fixtures and games NOT_RUN. This file is a proposed R10/C04 execution contract, not an experiment result. Only this staging document is written by this worker.

## Scope, authority and inspected identity

- ROOT: /home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_20261204
- RUN: /home/cosmosapjw/quantum/research/quartz_origin152_adaptive_memory_run_20261204
- Inspected HEAD: 1096bcaabc144b29b10a57007b0469a0c7af9904; historical source base 58a044e2588a81ae21e9c52a808b80a93ad117ea.
- Read ROOT/AGENTS.md, THEORY152.md, staging/NATIVE_SURVEY152.md and INVENTORY152.json; old train150.py, model149.py Net/serializer, train151.py fitting seam, external151.py Native/Lines, scripts/p2/learning151.py and state151 typed-state/search contracts.
- Source SHA256: train150.py a6c75e3c95208e85265c37c73ba412086b49245fde41a40304a4fc52cf6f5045; train151.py 98fa5b160177519fad7cd440110573250842ce50e1485091bc37b4c7f98b49c7; external151.py 69b9ff34cabee6b73929e05418c184aa57d27274a5ac30e1fc7af905c9cdaa33; learning151.py f31fc67524d010f0d42525cc86aa9953997cc8aabb8e3f2a05916253517c70f6.
- Actual active skill context: PhysMath Research Loop 1.3.0 at skill://plugins_6acdfbba921881919e0c17843706aef4/physmath-research-loop; SKILL.md, POLICY_INTEGRATION.md, CODING_LOOP.md and SUBAGENT_MODE.md read. The older executor 1.0.0 copy was initially inspected but is not current authority. Code Work SKILL.md was also read for future single-owner changes.
- Parent's boundary governs: no production/harness code changes or teacher/fit/game executions before explicit R10/C04 continuation; no recursive delegation, commits, pushes or deletions.
- Observed selected runtime from inventory: ROOT/venv Python3.12.13, Torch2.11.0+cpu, NumPy2.5.5, no visible CUDA. Repository GPU hardware prose is not a current runtime measurement. Use ROOT/venv/bin/python and one Torch/BLAS thread per worker.

## Scientific contrasts and frozen counts

Primary teacher contrast: fresh baseline versus adaptive-memory search, identical full native states, teacher-model bytes and requested work-token cap. Retired expansions can alter the eager search schedule; no equal-policy or equal-logical-trace claim is made.

Primary learned-weight contrast: independently fit B-teacher and M-teacher students from the same initialization within each seed, then play both with cold baseline PUCT. This isolates the intervention in teacher targets from memory use at play time.

Separate search-only contrast: frozen historical B1507 weights on both sides, baseline versus adaptive search, same openings, color swap and budget. This tests search-time memory without parameter learning.

| Quantity | Frozen proposal/parent decision |
|---|---|
| Native settings | All 23 inventory lanes |
| Training roots | 32 distinct nonterminal encoded inputs per lane, across at least 8 episode families where feasible |
| Calibration roots | 8, held out by actual state/input identities |
| Test roots | 8, held out by actual state/input identities |
| Play families | 2 heldout native opening families per lane |
| Teacher arms | baseline, adaptive |
| Teacher budget | 32 current work tokens per query (recommendation for R10) |
| Student initialization seeds | 1525101, 1525103 |
| Fits | 23 lanes × 2 teacher arms × 2 matched initialization seeds = 92 actual fits |
| Architecture/objective | D256 → ReLU H32 → policy logits and tanh value; masked pointwise CE + MSE |
| Optimizer | Full-batch SGD, learning rate 0.08, exactly 48 updates |
| Model selection | Fixed last update; no heldout/play-driven selection or tuning |
| Weight-effect games | 23 × 2 openings × 2 color assignments × 2 fit seeds = 184 |
| Search-only games | 23 × 2 openings × 2 color assignments = 92 |
| Play budget | 16 current work tokens per move on both sides |
| Ply ceiling | 120 additional plies after opening for non-Go; 128 additional plies for Go |
| Cutoff result | censored/unresolved with outcome null; never automatically a draw |
| Parallel ceiling | Two pipeline workers initially, one Torch/BLAS thread each; no nested overthreading |

Teacher-weight recommendation: use byte-pinned per-lane B1507 SmallNets as the common fixed teacher evaluator, generate every 152 target afresh, and train newly initialized students. This needs 23 × 2 × (32+8+8) = 2208 teacher queries before repeated mechanical fixtures. Historical model identity is permitted; historical teacher rows/results are not 152 observations. If R10 instead selects per-seed newly initialized teacher models, make that an explicit target-manifest change and double teacher queries; do not silently mix these designs.

The combined M-student plus adaptive-play arm is not primary and is not scheduled. No extra unplanned games are included.

## Candidate-independent panel, prior to teacher/model queries

Panel construction is rule-only native open/step/inspect. It invokes no search, model load, teacher or candidate score. Preassign deterministic episode IDs and split seeds; choose moves uniformly from a stable ordering of legal typed move descriptors with a local seeded RNG. Native terminal status can stop a rule trajectory; candidate performance cannot choose it. Save the actual initial options and every packed typed move ID.

Use episode-family seeds derived from SHA256("origin152-panel-v1|lane|split|ordinal"), taking the first 64 bits under a declared byte order. Exclude depth0 and preferably depth1 from sampled roots to avoid shared initial-board leakage. Sample up to four fixed successive eligible depths from each episode; collect at least eight train families. TicTacToe needs multiple episodes and deeper roots because one episode cannot contain 32 distinct nonterminal inputs. Go keeps its declared rules/komi and Chess960 its native initial index137 unless the frozen opening manifest explicitly says otherwise.

Generate splits and reject collisions deterministically before all teacher queries. Keep exact canonical config plus typed history, raw planes, x256 encoded as little-endian float32, legal policy mask, side-to-move and native board/rule metadata. A cryptographic digest is an index; compare canonical bytes to assert equality.

Use separate exclusions and diagnostics:

1. Full replay identity: initial config/origin and complete typed history.
2. Encoded-input identity: exact float32 x256 bytes, including aliases with different history or legal masks. Full input duplicates cannot be split across train/cal/test/play openings.
3. Semantic state alias where independently available: TicTacToe board plus side-to-move, including histories that reach the same board. Record symmetry orbits separately; applying D4-orbit exclusion is a stronger optional frozen rule, not assumed identical to byte identity.
4. Shared opening/trajectory lineage: episode family and prefixes. All sampled roots and any teacher warmup roots from one family stay in one split. Memory stores never cross split or episode boundaries.

Reserve heldout roots/openings first, then retain train candidates that avoid all heldout identities; order is fixed independently of teacher outcomes. A collision drops the candidate family or its colliding root according to the frozen generator rule, records its reason, and takes the next predeclared seed. Do not duplicate a row to meet32. Bound rule-generation at512 candidate families per lane/split. If a target count is not reached, write actual eligible count, duplicate/terminal rejection counts and the specific shortfall; hold that lane's dependent execution for parent disposition rather than inventing32.

The final preteacher manifest includes per-lane counts, distinct full-state/input/semantic keys, family allocation, exact opening paths, no-cross-fold equality checks and all rejections. Freeze its SHA256 before search. Later postplay trajectories can converge onto a training input; record these encounters explicitly as exposure/overlap and retain the scheduled game, rather than relabeling it unseen or selecting a replacement after outcomes.

## Teacher execution and memory lifecycle

For each ordered episode, create separate baseline and adaptive sessions from the exact same frozen initial sampled state. Step them through the same precomputed typed moves, independent of either search's chosen move. Each query sees the same config, full history, current player, legal typed actions and teacher model bytes. The teacher states remain coupled even when chosen actions differ. Sampling can therefore probe a previously unselected branch without selecting examples using candidate outcomes.

The adaptive session retains its genuine owned memory across the episode. Baseline retains none. No artificial duplicate query is counted as a new input or independent family. Calibration/test episodes have their own empty stores; their searches produce heldout target diagnostics without changing fit choices. If memory rarely hits in the frozen workload, that is an observed mechanism limitation, not a reason to replace the panel after seeing targets.

For every query save the complete request and response, schema, full canonical state identity, model file SHA256, native digest+algorithm and model byte count, code/binary identity, seed, native selected typed action, fresh visits, target types, actual iteration/evaluation counts, memory receipts and complete CPU/wall costs. Alternate paired query execution order deterministically to reduce ordering effects.

Policy target: sum fresh visit counts over all legal typed actions, then normalize at temperature1. The native response must supply fresh-only visit counts and target/fallback type. A zero-fresh-visit fallback is recorded explicitly and never described as fresh visits. For Chess960, sum typed target mass into the shared policy_idx before the masked policy loss; preserve distinct typed move provenance.

Value target: search.root_value in current-player perspective, with its native value_target_type. Nonterminal values are bootstrapped fresh-backup means or current-epoch leaf values, not game outcome labels. A native-terminal exact value carries the rule receipt. Since sampled roots are nonterminal, ordinary value targets will generally be bootstrapped. Transport a child value by parent.current_player × child.current_player rather than assuming every move alternates.

Teacher counts and query results cannot establish stronger learning or playing strength. Record target disagreement, fresh support, value difference, physical evaluations, restored edges and full cost before fitting.

## Native API contract accepted by parent/native owner

Endpoint: --state152, line-delimited JSON. Existing open/inspect/step/search/certify/close typed semantics remain. open accepts lane, complete packed history and initial_options; inspect(include_features=true) returns x256/raw_planes/n_actions/config/history/current_player/terminal/outcomes/legal descriptors.

search request: session_id, state_version, arm = baseline|store_only|stm|adaptive, iters, seed, model_path. For this panel iters denotes current work-token cap:

revalidation_forwards + actual MCTS iterations <= requested_iters.

Root construction allows at most one additional physical forward. Native fields required: requested_iters, iterations, root_visits_delta, evaluator_calls, root_evaluator_calls, revalidation_forwards, work_tokens_used, n_actions; typed policy entries {move_id,policy_idx,prob,visits}; policy_target_type/fallback_type; root_value/value_target_type; model_bytes/model_digest/model_digest_kind.

model_digest_kind is fnv1a64_noncryptographic_bytes_index. It is not the authoritative byte identity. Parent SHA256 pins the file; native epoch compatibility compares actual full model bytes plus encoder/evaluator contract. Before/after file SHA checks bracket queries and files remain immutable after publication.

search.memory includes epoch_forks, revalidated_nodes, stale_evaluator_hits, restored/retired nodes/edges, zero initial live N/W, miss/eligible/stale counters, STM/LTM byte usage and clocks. Stale evaluator hits must be zero. Root revalidation contributes to revalidated_nodes and root_evaluator_calls, never a duplicated physical debit.

Frozen native defaults supplied by owner:128 expanded records/2MiB total owned-store cap, capture64/restore32, STM64/LTM64. Nonroot stale revalidation is bounded by max(1,iters//4), with ordinary-iteration allowance preserved for tiny caps. Physical evaluator counts need not equal work tokens. Report both and use full-operation/process cost for actual compute comparisons.

## Actual fitting and auditable model identity

Copy or import only narrow independent primitives: Net, weights, bytes_net, strict loader and tensors_native/root_loss. model149.py and train150.py import historical orchestration and fixed paths at module import; importing the whole driver is not safe. The new harness must own current paths, manifest and seeds. Pointwise objective is

L(theta) = mean_i[-sum_a pi_i(a) log softmax_legal(f_theta(x_i))_a + (v_theta(x_i)-z_i)^2].

All retained roots have unit weight. Each matched seed initializes once, writes init.bin and clones the identical parameters for B/M fits. Use actual backward plus SGD step48 times; preserve per-step finite loss/gradient checks and update counts. Save initial/final SHA256, Euclidean/max parameter delta, nonzero changed parameter count, actual forward/backward counts, learning curve, full fit CPU/wall, Torch/version/thread/seed configuration and exact data manifest identity.

No requirement forces B/M models to have different bytes. Equal targets can produce exact aliases. Record alias groups and avoid treating them as independent model effects. Final bytes equal to initialization yield no demonstrated weight update even if an optimizer command executed; preserve that observation.

Roundtrip binary serialization must preserve exact bytes. Native inference of the written model must agree with the Python network under justified float32 tolerance on selected real native inputs; action alias mass is aggregated correctly. All92 saved model receipts must match actual on-disk bytes and each postgame search receipt's native digest and model byte count.

## Actual-fit epoch fixture

Run one dedicated same-session fixture per lane, using the first fixed train root and the first M-student initialization seed. Before its actual fit, search adaptively with init.bin to capture an owned capsule. Keep that session/store alive across the actual48 updates and write final M.bin. Search the same full state under that final file.

Require and save: unchanged rule/full-state identity; actual initial/final SHA256; changed parameter evidence; epoch fork/revalidated-node evidence; stale_evaluator_hits=0; current model digest/byte count; fresh initial live counters zero; physical root and descendant revalidation forwards debited correctly. If trained bytes alias init, report no actual model-change fixture for that lane and use an already scheduled changed fitted model if one exists, without synthetic weight edits or extra fit selection. If all scheduled fits alias init, the model-change obligation stays unverified.

This fixture does not train from old capsules or include fixture search rows in the teacher panel. Its costs are separated from experimental teachers/play but included in total campaign cost.

## Native play

For each heldout opening and color assignment, maintain a native session through the complete typed trajectory. Search the side-to-move's explicitly selected model, verify current bytes identity, validate chosen typed action against legal descriptors and step natively. Use deterministic seeds derived from fixed lane/opening/seed/side identifiers. For weight-effect games both players use baseline; every move is cold and no memory controller differs between the students.

For the separate search-only games both players use the same lane B1507 model. Only the assigned adaptive player's persistent memory receives adaptive searches; baseline searches neither retain nor restore. Native rules are the referee. Preserve final terminal metadata and perspective mapping.

At ply or process deadline, preserve partial trajectory and mark censored with null result. Record an exact native draw separately from a cutoff. Report wins/losses/native draws/censored/errors, per-lane opening-pair outcomes and censor bounds. Repeated colors, fit seeds and potentially identical transcripts are paired/repeated measurements, not 184 independent positions. With only two opening families per lane, broad strength inference is exploratory; show raw paired outcomes and avoid a precision claim based on move counts.

Suggested operation timeout60s and pergame wall ceiling180s, each separately labeled. A timeout preserves pending request, process output and completed receipts; incomplete in-flight evaluations remain unknown.

## Minimal implementation/verification and output handoff

After parent R10/C04 continuation, proposed owned files: D/learning152.py and one focused test file assigned by parent. Parent/native owner controls production memory/state152 Rust files. No old151 driver or asset is modified.

Implementation order: parameterized native wrapper and pure serializer/loss → rule-only panel and overlap validation → paired fresh teachers →92 actual fits and23 actual-fit epoch fixtures →184 common-search weight games →92 frozen-weight memory games → aggregate report. Save checkpoints after panel, each complete teacher episode, each fit and each game.

Focused acceptance: panel determinism and actual overlap detection; typed alias target aggregation; value perspective and target provenance; changed gradient/serialized bytes and finite48 steps; native/Python inference agreement; all23 state/model shapes; actual epoch mismatch revalidation; illegal action/timeout/censor accounting. Native owner supplies structural resurrection/union/identity tests; this harness reads their actual receipts rather than substituting a fake memory simulator.

Suggested artifacts under RUN/learning152: frozen PLAN152.json/PANEL152.json; perquery raw JSONL and stderr; teacher rows; init/final .bin files and .fit.json receipts; epoch fixtures; pergame transcripts; LEARNING152.json and SUMMARY152.md. Report source/binary/manifest/model SHA256s, costs, target and model aliases, completed/failed/censored counts, overlap diagnostics and observations separating mechanism/search/learning.

Current conclusion: sources and contract are inspected; new pipeline execution is NOT_RUN. Next action is parent R10/C04 freeze/assignment, then implement the bounded file scope and run the planned native pipeline.
