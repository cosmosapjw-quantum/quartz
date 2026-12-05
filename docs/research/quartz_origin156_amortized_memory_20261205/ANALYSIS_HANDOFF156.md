# Origin156 analysis and reconciliation handoff

## Scope and status

Implementation prepared against the final intended `research156.py`, `gate156.py`, `fit156.py`, `EXECUTION_CONTRACT156.json`, and prospective `HARNESS_RULES156.json`. The source identities are recorded in `ANALYSIS_INPUTS156.json`.

**Implementation verification only:** 29 synthetic tests pass, including deliberate metadata and coherently rehashed raw-array contradictions. No Origin156 campaign result was read or fabricated. This agent did not mutate the remote campaign, D, RUN, Git, publication or backup. Root owns deployment and scientific execution.

The first adaptation witness is `verification/red01/receipt.json`: the parent155 reconciler rejected a synthetic156 Q record at its mode check. `TEST01.log` preserves an environment failure (`pytest` unavailable). The final suite uses standard-library `unittest` plus NumPy; `TEST04.json` binds its exact source hashes, process ID, wall/child CPU measurements and raw log. Synthetic tests are not performance or allocation evidence.

## Deployable modules

- `analyze156.py`: complete-session cost/paired factorial, fit, original-gradient, learned-gate, native-game and external-receipt aggregation. Its import does not require a live repository; execution imports the actual root `research156` and invokes its frozen-input/release guard.
- `reconcile_fit156.py`: pure NumPy, no Torch or model execution. It binds actual teacher/reference tensors, source identities, model bytes, acceptance scope, every captured original stream, and execution counts. It independently reads every array, checks file/array hashes and step indices, and recomputes all recorded primary norms plus captured protected-head norms, inner products, beta and direction arrays.
- `test_analysis156.py` and `synthetic156.py`: reproducible synthetic tests only. `build_reconciler156.py` is retained construction provenance, not the authoritative final implementation and must not be rerun over the final reconciler.

Root can copy the two deployable modules beside `research156.py` and `fit156.py`, then execute with the actual remote venv:

```bash
python analyze156.py --windows 2
```

Default output is the root D directory; `--output-dir` changes only the output destination. Neither analyzer nor reconciler runs training, search, external engines or allocation updates. The output functions never edit input receipts. A missing or inconsistent required raw input stops analysis. External receipts may still be explicitly pending, and `campaign_coverage_complete` remains false until both windows and the audited 76 external receipts are present.

## Report outputs and fields

| Output | Main contents |
|---|---|
| `COST_PAIRS156_ALL.json` | Main matched M/F, G/F, G/M, T/G, T/B, B/G complete-session cost contrasts |
| `BINDING_PAIRS156_ALL.json` | gate/legacy155, model/legacy155, model_gate/legacy155, model_gate/gate, model_gate/model |
| `REPEATED_COST_GROUPS156_ALL.json` | Same semantic cell across the two windows; repeated-measurement geometric CPU ratio |
| `LEARNING_PAIRS156_ALL.json` | All 46 lane/seed pairs for each declared learning contrast, including Q/P and T/G |
| `RESULTS156_ALL.json`, `RESULTS156.json` | Source identities, complete aggregation, raw evidence maps, reconciliation summaries, missing/unknown coverage |

`--windows 1` writes the corresponding `WINDOW0` outputs. It still requires the fit/gate/native-game receipts; it is not a partial-training report.

Each cost pair has `lane`, `family`, `window`, `kind`, `context`, `queries`, `cap`, `resource`, `comparison`; `candidate_raw` and `baseline_raw` each contain an absolute path and SHA-256. CPU fields are `candidate_allin_cpu_ns`, `baseline_allin_cpu_ns`, `cpu_ratio`, `log2_cpu_ratio`, with logical/physical counts alongside them. `query_equality` and `per_query_equality` keep model identity, policy, chosen action, root value and logical iteration equality separate. `fixed_logical_parity` requires all five. A semantic mismatch remains visible and blocks equal-work allocation credit; it is not hidden by equal selected actions.

Cost validation enforces native whole-lifetime CPU plus client CPU exactly once. Binding/header/gate/operation timers appear only as nested diagnostics. The factorial binding scopes are verified from each actual bind receipt, chain, ordinal and query flags. Trace inputs are pre-query lagged values, binding changes reset state, B zeros only its two lagged input slots, and recurrence uses the frozen decay/pair definition. Model identity is checked against the frozen F or epoch_D bytes, with the explicit terminal no-model exception.

Each learning pair contains `candidate_raw` / `baseline_raw` maps with `fit`, `model`, `teacher`, `initial`, `gradient_archive`, and `acceptance` path/SHA identities. Fields include `candidate_test_base`, `baseline_test_base`, `candidate_test_proxy`, `baseline_test_proxy`, their raw improvements, `train_cpu_ratio`, teacher arm labels, same-target/reference/init flags, and byte-alias status. The test base is the producer's CE+MSE at fixed final48. The proxy is its finite reference-search worst-member regret; it is not true Q. P/Q local acceptance compares to that arm's own current post-base SGD state. Q algebraic pulls and cached H/value/policy counters stay separate from P autograd head calls.

The analyzer checks all 368 original fit archives and all three gate archives. Gate checks include actual G12x8/T14x7/B14x7 dimensions and 113 parameter values, every original 512-step named tensor and norm, acquisition/log identities, final-operation training-target differences, and complete paired acquisition cost. Equal parameter count is reported without an architecture-equivalence claim.

`native_games.search[comparison]` and `native_games.weight[comparison]` contain `raw_ids`, `eligible_raw_ids`, per-lane/family counts, opening counts, alias exclusions, unknown completion bounds and `macro_completion_interval`. `raw_games[id]` supplies its exact receipt path/SHA. Aliases remain in the diagnostic totals but earn no strength credit. Empty eligible lanes contribute explicit [-1,1] bounds, and missing eligible families are listed. Bounds are deterministic possible-completion bounds, not confidence intervals. Root allocation must apply the frozen missing-family block. External rows remain unequal-budget diagnostics and receive no allocation credit.

## Allocation evidence wiring

Root's updater should use the frozen rules and source identities without modifying fit losses or counts. `harness156.credit` will re-hash the actual raw paths. Recommended stable component names retain physical receipt identity; contrast relabeling does not generate a second component.

| Rule event / candidate | Report selection | Raw components |
|---|---|---|
| binding_cost / N156-R01 | binding model_gate/legacy155, fixed_logical, both windows/all four lengths | `cost:<cell-id>` for each candidate and baseline receipt |
| trace_cost / N156-R09 | main T/G, fixed_logical, both windows/all six contexts | `cost:<cell-id>` |
| Q_fit_cost / N156-R07 | learning Q/P, all 46 lane/seed pairs | `fit:<lane>:<seed>:Q/P` and their gradient/acceptance identities |
| Q_heldout / N156-R03 | Q/P test base and proxy, equal 50:50 bounded relative gains | same fitted raw sources, learning namespace |
| trace_heldout / N156-R09 | T/G test base/proxy; teacher difference explicit | T/G fitted sources, learning namespace |
| trace_search / N156-R09 | search T/G all46 starts | `game:<id>` |
| trace_blind_ablation / N156-R09 | search T/B all46 starts | `game:<id>` |
| Q_weight_games / N156-R03 | weight Q/P all184 starts/two openings, aliases excluded | `game:<id>` |
| trace_weight_games / N156-R09 | weight T/G all92 starts, aliases excluded | `game:<id>` |

For Q/P fitted sources, use individual labels as component names (for example `fit:gomoku7:1565101:Q`), not the slash-pair as a physical key. Teacher/model/gradient/acceptance components can use their corresponding stable role-qualified key. Namespace and estimand separation occurs in the existing harness context. No new evidence should be created for the R02 amortization diagnostic derived from already credited binding cells.

The two windows are averaged inside each semantic cost group, then within lane and equally across the six families. They do not count as independent trials. The same aggregation can be obtained by averaging the balanced raw pairs. Strength uses within-family equal-lane completion bounds and equal family weights; this retains the declared lane mix when byte-alias exclusions differ. A missing family cannot be silently removed.

## Validation boundary and remaining integration

Synthetic checks cover all eight fit modes; accepted and zero-direction Q streams; provider/CPU-call/cached-row/input/final-model/acceptance-scope tampering; coherently rehashed primary, direction and step-array contradictions; missing binding receipts, wrong ordinals/scopes and lifecycle flags; actual gate shapes and all 512 gate norms; whole-CPU double-counting; causal blind traces; unequal logical work despite equal actions; repeated windows; missing families and aliased games; and learning source/cost fields.

These checks establish implementation behavior on their fixtures. They do not replay the entire training trajectory from scratch or prove that an adversarial producer computed the declared objective. Production correctness remains source-bound to the actual independently reviewed fitter/native driver, archive identities, capture points and prior actual Torch integration evidence. The numeric statistic cross-check allows a conservative float64 reduction-order tolerance; source/tensor bytes and counters require exact equality.

Root should perform independent source review and then run the analyzer on the actual completed campaign. Any actual discrepancy must preserve its original record and stop the affected claim rather than repair or relabel the experimental data. No driver defect requiring changes outside this agent's owned directory was found during source review.
