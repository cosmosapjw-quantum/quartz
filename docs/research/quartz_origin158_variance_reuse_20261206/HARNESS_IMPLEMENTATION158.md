# Origin158 evidence materializer: implemented contract

## Status and exact validation scope

The source implementation is complete in local staging. The primary materializer and adapter passed independent source review after concrete defects were reproduced and repaired. The prospective policy-head deployment extension and immutable command-cost snapshot also passed their separate independent source review. Actual C08 campaign materialization has not yet run; no synthetic control is presented as a game, training, or performance result.

The last actual local command was `python3 -m unittest -v test_harness158 test_analysis_adapter158 test_head_deploy_adapter158 test_command_snapshot158`: 31 tests passed in 2.257 seconds. `HARNESS_LOCAL_VERIFICATION158.json` binds the eight source/test files, the prior and latest test receipts, and the observed failing controls before repairs. The primary independent review is `HARNESS_INDEPENDENT_REVIEW158.json`, SHA-256 `e816bf6b4db8878ba336e72f1f69a1039c3a603a003659ef0ea35a63b0c1d7c3`.

The controls establish accounting and source-admission behavior on labelled synthetic inputs. They do not establish population-level strength, generalization across all games, or the original Gomoku7 P2 target.

The final extension review is `HEAD_DEPLOY_ADAPTER_INDEPENDENT_REVIEW158.json`, SHA-256 `5b5cf4068b84bf2f3b321de148d962c2d0deeda4865adbaeaee8e86ef225cd99`. It records no remaining blocker in the identified source/control scope and leaves actual C08 materialization/replay pending. The owner verification receipt is retained exactly as read by that independent review; its earlier pending-review state is superseded by this separate review record rather than rewritten.

## Scheduling weights and transported history

For a candidate, namespace, and unit, the inherited score is one quarter of the mean final157 `namespace_priorities[namespace][unit].log_priority` among its compatible direct157 parents. The materializer records each parent's original prior, historical empirical contribution, and historical event IDs. An unavailable compatible namespace receives a labelled zero fallback. The separate common158 global lineage fields remain unchanged.

New observations are admitted only to their declared direct consumers. A finite observed gain is clipped to the interval [-0.25, 0.25]; distinct compatible events in the same resource context use a declared equal mean. These are research scheduling choices, not Bayesian posterior updates. Every namespace/unit/context binds one canonical resource-plus-workload contract. Reusing a context name for incompatible contracts is rejected.

The proposal distribution is 20% uniform exploration plus 80% softmax of the compatible inherited score and current context score. A separate distribution is retained for each context. The top-level unit slot mirrors its named primary context; CPU-limited and fixed-update results are never silently averaged. The fixed-roster KL check compares the current distribution with the inherited-prior distribution on that same roster. It is a bounded scheduling-drift statement, not a performance guarantee or a comparison across different candidate counts.

The historical mutation registry retains all 1,091 inherited157 contexts and all 20 final157 candidates, for 1,111 distinct contexts. Every entry preserves its original payload and failure information and receives a named component-preserving proposed158 route. Existing historical scalar priors remain labelled as scalar priors. The registry explicitly reports zero individual historical mutation executions, zero upgraded historical failures, and zero new empirical credit from history. Actual new158 consumer receipts are recorded separately.

## Direct scientific consumers

| New consumer | Candidate | Namespace and unit | Resource context |
|---|---|---|---|
| Native `cv_adaptive1` versus `uniform4` | N158-R03 | cost: relative CPU saving; learning: nats per root | `head_fixed96` and `head_cpu_limited`, separate |
| Native `cv_damped1` versus `uniform4` | N158-R05 | same two typed metrics | same two separate contexts |
| Full-network J/F learning | N158-R06 | learning: relative held-out test-loss reduction | `fullnetwork48_test` |
| J/F root queries | N158-R06 | root proxy: named512 reference regret reduction | `named512_horizon3` |
| J/F native games | N158-R06 | strength: signed terminal utility | `native_transfer` |
| Deployed `cv_adaptive1`/`uniform4` head root queries | N158-R03 | root proxy: named512 reference regret reduction | `head_deploy_fixed96` and `head_deploy_cpu_limited`, separate |
| Predictable-stop overrun observation | N158-R07 | stopping: budget-overrun fraction | diagnostic only |

The other native head arms, M/F learning, same-F memory search, external routes, accuracy invariants, and finite reserve prototypes remain visible diagnostics. R04 receives no separate proposal benefit without its own ablation. C01 finite-grid correctness and the C02–C10 finite prototypes receive no empirical performance score from implementation checks.

## Source identity, aliases, and event admission

A scientific event is identified by its origin, typed estimand, semantic consumer, comparison, resource/workload contract, raw physical content hashes, and any explicit correction link. A rewritten summary or renamed display key does not create a new event. A changed value under the same event, or replacement raw data under the same logical event, requires an explicit correction. The original event remains visible as superseded and is not rewarded alongside its correction.

Raw content is deduplicated by SHA-256 while retaining all logical component roles and source paths. Additional paths for the same semantic source are preserved as provenance aliases. Changing the role or content binding of a logical component requires a correction. Shared F models, shared fit receipts, and the shared184 named reference roots do not become additional independent replications.

The output field `admitted_support_components` counts source bytes supporting admitted events, including events with zero or negative scores. It does not count positive gains or independent trials. Event score signs are reported separately. Native game censors and failures remain unknown endpoints; the finite completion range is not a confidence interval. An interval containing zero yields zero scheduling score. Typed cycle-void outcomes have no assigned terminal utility and yield zero strength score. Byte-identical transfer models also yield zero transfer reward.

## Binding the native head and deployment interfaces

The head adapter verifies the actual producer's 14 comparisons and 207 paired observations per comparison. It independently aggregates windows within seed, seeds within lane, lanes within family, and six families equally. Three timing windows of a fixed deterministic trajectory are not treated as three independent learning runs.

CPU thresholds are bound to the immutable per-input calibration: the maximum of 0.02 seconds and the median of three fixed-update `uniform4` whole-child CPU observations. Both candidate and baseline rows are matched to their exact invocation cells, input manifest, requested budget, output weights, update cap, native stop reason, and measured whole-child CPU. The reported overrun uses this authoritative budget. Fixed-update runs cannot claim a CPU threshold.

The secondary deployment adapter consumes the prospectively fixed window0 `cv_adaptive1` and `uniform4` outputs. Each paired root is connected to its exact head receipt, final head weights, initial network, head-input metadata, native deployed model, and deployment receipt. The recorded nonpolicy parameter hashes must be unchanged. The receipt must record the single finite float64-to-float32 projection and finite native policy/value errors at or below exactly 2e-5.

All 2,208 consumer records, 1,104 pairs, 276 derived model cells, and 6,624 paid queries remain visible. All-pair, byte-alias, and conditional nonalias summaries are distinct. The nonalias score requires all six families, while the raw all-pair panel retains all eight roots and three seeds per lane. The deployment uses the exact184 existing named512 references; its new reference-query count is zero. Its two resource contexts cannot modify the existing full-network J/R06 primary context.

## Complete cost and materialization

The source graph carries frozen head/engine contracts, generated input manifests, producer identities, all used summary identities, and actual raw components. Completed command receipts record scientific process lifetime, waited descendants, and launcher CPU exactly once. All retained failed or repeated command attempts remain paid costs. Inner phase, query, fit, and head timing clocks are retained as descriptive subsets and are not added to the complete-command total.

The deployment preparation, root-query, and summary commands each require a successful receipt bound to the frozen launcher, exact argv file, producer source, and engine plan. Their complete-command sum is explicitly a subset of the overall completed-command receipt snapshot. Existing reference acquisition is not charged again as a newly performed reference query.

Before C08, after every scientific command has completed, the root caller runs `command_snapshot158.freeze_science_command_snapshot(common158, scientific_phases=closed_scientific_phase_names)`. This writes `RUN/SCIENCE_COMMAND_SNAPSHOT158.json` with schema `origin158_science_command_snapshot/v1`, the explicit phase contract, cutoff declaration/time, exact receipt path/SHA/bytes list, failed/repeated attempts, engine-plan and writer identities, and derived cost totals. Every specified phase must be represented and, by default, have a successful completion. A separately supplied `required_successful_phases` can represent a declared blocked-only phase without fabricating success.

The adapter consumes that fixed snapshot and does not glob the live cost directory. Later harness, review, or restore receipts do not alter the scientific analysis signature. Repeating the freeze function validates and returns the first snapshot unchanged. A modified member is rejected, and duplicate receipt SHA values are rejected at creation and consumption: another path to identical receipt bytes is not another paid execution. The deployment cost subset independently rejects the same alias duplication.

After common158 admits C08, `harness158.run(common158, "C08")` constructs canonical `ANALYSIS158.json`, `MATHHARNESS158.json`, `MUTATIONS158.json`, `HARNESS_SUMMARY158.json`, and `WEIGHT_TRANSITIONS158.json`, plus an immutable version directory and a creation-cost receipt. It requires the exact admitted stage prefix. C09 and C10 each admit their candidate first and then materialize the corresponding roster.

Exact replay verifies both the immutable version outputs and all five current canonical copies. A drifted copy is rejected rather than silently accepted or repaired. A valid replay preserves the original output bytes and original creation-cost receipt and admits no new event. Source verification, adapter work, and all output writes are included in materialization CPU and wall cost; the final small receipt write is the explicit excluded tail.

## Handoff and remaining checks

Publication, backups, duplicate-bundle cleanup, and final restore remain under the root agent's existing authorized stage workflow. The local implementation files are not a separate published repository.

The next check is actual C08 materialization after all engine, head, deployment, and complete-command receipts exist and the scientific-command snapshot is frozen. The first materialization and subsequent replays use that same immutable snapshot. Any actual schema mismatch is an integration failure to preserve and repair; a synthetic pass cannot replace this check.

Next / upcoming task: freeze the closed scientific-command snapshot, bind and materialize actual C08 evidence, and verify exact replay before publication.
