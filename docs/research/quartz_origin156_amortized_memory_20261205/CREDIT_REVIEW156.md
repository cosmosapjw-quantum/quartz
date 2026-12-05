# Origin156 scientific-credit review and correction

## Verdict and ownership

The initial updater contained a concrete source-to-score validation defect and a coverage defect. Both were demonstrated against its actual `main()` with isolated synthetic files before the source was changed. After the parent explicitly delegated updater ownership, only local `credit_results156.py` and local review/fixture artifacts were changed. Frozen science sources, the allocation implementation/rules, remote D/RUN, Git and NAS were not modified.

The corrected updater is ready for the parent's actual-data invocation. Its seven focused synthetic checks pass. This is not an assertion that actual campaign credit has already executed or that any scientific gain was observed.

| Source | SHA256 |
| --- | --- |
| Original updater | `adf560bab7d0a95ebd8688c61c955b803e25fd931a3d6bf51c5cd9220f8fcb4d` |
| Corrected updater | `9c1cec99b9fe0a1d2567d39fab4c8682b61126f4e8d2dd24b1f8315b55519f21` |
| Focused test module | `3170c51aaa5adc32acdb32ed53cacf7cd4933499a721ffba13c8a4f6bad239dd` |
| Unchanged `harness156.py` | `37555e1fca23131379864c24dd5dc82af8f5057ced529c283ca4de1057cf4cee` |
| Unchanged `HARNESS_RULES156.json` | `57062ac8b104fa9554405b865a116e1076809cdb0e941de88d8d0a1847f1316f` |
| Unchanged analyzer | `94487d4d27d1956f494fbea693ede82c16cd679cd91d0227a7ab7e4b3ad0f215` |
| Unchanged fit reconciler | `3587256cd008750df3fdf3dd1b9f11c74d2d9806d5fa2d89fadbc9de1781bf63` |

## Findings demonstrated before correction

### Derived numerical values were not bound to raw reports

The original updater verified referenced raw-file hashes but used the separate pair tables' `log2_cpu_ratio`, `log2_train_cpu_ratio`, heldout values and flags directly. The pair-table files were not pinned in the preempirical input snapshot, and their values were not reconstructed from the raw report JSON. The strength branch likewise trusted the interval and eligibility summary in `RESULTS156.json` without reconstructing it from the registered game reports.

Consequently, unchanged raw reports and correct raw-file hashes were compatible with a flipped derived cost sign or strength interval. This was a validation gap, not evidence that the real campaign files had been altered.

### Total count and lane coverage did not establish exact seed coverage

For learning events, 46 rows and the set of 23 lanes were accepted without checking every declared `(lane, seed)` exactly once. Replacing a lane's second-seed row by its first-seed row preserved both conditions. The raw component dictionary deduplicated that repeated fit, but the numerical score still counted the repeated derived row. This changed the intended within-lane two-seed mean.

### Actual red evidence

`credit_verification/RED01.json` records the original source hash and test command. All four intended rejection tests failed because the original updater completed a harness update instead of rejecting:

1. Flip the derived Q/P fit CPU log ratio while keeping actual fit files/hashes unchanged.
2. Duplicate one lane's first seed and omit its second seed, retaining 46 rows and all lanes.
3. Flip the derived binding full-session CPU log ratio while keeping all actual cell files/hashes unchanged.
4. Change a raw-loss game's aggregate strength interval to a positive interval without changing game files/hashes.

The command exited 1 with four failed assertions and four observed `HARNESS156_UPDATED` messages, all inside temporary synthetic directories. The red log SHA256 is `7359a0038b43afb94801d9371185b761b0ac92ff5f9026cd78539bb602dfd7e9`. The original updater bytes are preserved locally as `credit_verification/credit_results156_before.py`.

## Corrected source-to-score path

The updater now completes all declared input reconstruction before writing the preempirical snapshot or any harness event.

For cost events it constructs the exact expected contrast from the frozen driver's cost/binding specifications, including both windows. Candidate/baseline IDs must match that full set with no duplicates or omissions. Canonical raw paths must be the declared cell files and must agree with the analyzer's raw source index. Each raw report passes the actual `analyze156.validate_cost_record` checks, including full CPU composition, fresh-root accounting, binding receipts and causal traces. Frozen/epoch model identity is checked. The updater calls the actual `analyze156.cost_pair`, compares the complete reconstructed row with the saved pair, and requires fixed-logical equal-work parity before credit.

For learning events it requires every declared lane/seed pair exactly once. Fit evidence is tied to the exact planned fit/model/teacher/initialization/archive/acceptance paths and byte identities, the complete unique original-fit reconciliation index, the declared producer source identities, completed 48-update status and fixed-final-update selection. It calls the actual `analyze156.learning_pair` on the raw fit reports and compares the entire reconstructed row. Training CPU and heldout numerical values used for the score therefore come from those raw fit records rather than an unchecked derivative.

For strength it requires the full declared 736-game source index and paths. It invokes the actual `analyze156.analyze_games`, which rechecks the declared game specs, model identities, alias eligibility, outcomes and perspectives, successful terminal exits, per-move identities and accounting. Its freshly calculated raw index and complete family summaries must equal the saved results. Credit uses those reconstructed summaries.

The updater also verifies the analyzer, fit reconciler, frozen allocation implementation, rules, plan, binary, panel, scoring and contract identities. Derivative JSON is parsed and hashed from the same read bytes, and its identity is checked again after reconstruction. The preempirical and final update records preserve all derivative input identities and the verified raw source map. One file identity is shared across the correlated reconstruction paths rather than represented as independent evidence.

The fit boundary remains explicit: the updater verifies unchanged original-gradient archive bytes and their source-bound reconciliation receipts; it does not replay SGD, reconstruct the gradient from the declared loss, or rerun heldout model inference. The original analyzer/reconciler evidence retains that role. Likewise, game replay through the engine is not performed by this accounting pass. No new training or strength observations are created.

## Allocation semantics preserved

No score definition, candidate mapping, update bound or proposal-floor rule changed. The nine frozen rules remain authoritative.

- Binding full-cost credit remains the static paid-G `model_gate/legacy155` contrast. It is not extended to bare F/M or temporal controllers.
- Fixed-logical cost credit requires complete-session CPU and logical-work/output/model parity. CPU-adaptive comparisons retain descriptive status and do not earn equal-work speedup credit.
- Each semantic cost context contains exactly windows 0 and 1, whose log ratios are averaged before lane/family aggregation. Two windows create one repeated-measurement comparison, not two independent strength trials.
- Learning credit retains the clipped relative test-base and finite-search-proxy improvements, the frozen lane-then-equal-family macro and no heldout checkpoint selection.
- Strength uses deterministic unknown-outcome completion bounds. Failed/censored outcomes stay unknown; aliases receive no strength credit. Missing eligible families block a performance event; empty lanes are not silently renormalized away.
- Cost, learning and strength stay separate namespaces with explicit dependence. A completed fit is one raw component; its teacher, initialization, model, archive and guard are supporting provenance rather than additional trials.
- Canonical file-based component keys retain namespace/estimand deduplication. Repeating an event must match its context, raw identities, artifact, score, metrics and no-independence flag. It reuses the existing event without changing priority or adding credit.
- Old theory witnesses, implementation tests, inherited performance, duplicate amortization diagnostics, external unequal-budget results and unexecuted mechanisms remain uncredited under the frozen rules.

## Focused validation and limits

`credit_verification/GREEN01.json` binds the final source and tests to a real local run with return code 0. All seven checks passed:

1. Derived fit CPU sign tampering is rejected before any harness or preempirical mutation.
2. Duplicate/missing seed coverage is rejected before mutation.
3. Derived whole-session CPU sign tampering is rejected before mutation.
4. Derived strength interval tampering is rejected before mutation.
5. A correct fit cost event updates once; a retry preserves the identical harness and single event.
6. A correct binding comparison credits the actual negative cost score, averages both windows once, retains 92 semantic comparisons and 368 unique raw cell components.
7. Correct game credit follows the actual 46 raw losses and gives negative strength allocation.

The final green log SHA256 is `a7eaf274e196597cfd9f0a6cd8b6f8fe0d510318be51d412f276f7ca38313b18`. These fixtures deliberately use synthetic model/archive identities; they are not NN fits, native games or scientific performance evidence. The test harness substitutes a temporary `common156` and `research156`, and all writes occur under temporary local roots. No live research module or remote resource is invoked.

After the correction, exact hashes confirmed that the science driver remains `ce66f7fb3363d73cd5ce82351fb490a9a64ae94fbfe669c2bbc05ac5fa6cfce0` and fit producer remains `96e5ae8d31ff58cb54f10fd561d6c7edfd4d6d9b8bd50620df4010eda064b2b3`, alongside the unchanged harness/rules/analyzer/reconciler listed above. Actual-data application and publication remain the parent's next step.

## Earlier preparation-resume condition

The current local `prepare_science156.py`, SHA256 `0fcc15c3628edcba9fcda58d3a69717194e3ad8b400e589502690a32fc75fed1`, now requires `old['input_sha256_after'] == old['input_sha256'] == inputs` at reuse. This resolves the conditional zero-exit/post-input-validation resume defect recorded in the C06 amendment. The parent reports C06 completed with actual exit 0; this review did not rerun C06 or reclassify its historical source receipts.
