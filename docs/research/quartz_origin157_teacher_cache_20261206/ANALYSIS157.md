# Origin157 analysis and prospective binding contract

The analysis consumes actual, completed artifacts. It does not synthesize game outcomes, treat unavailable results as draws, substitute original timing for controlled retiming, or count a byte-identical model as strength evidence. `ANALYSIS_PROTOCOL157.json` binds the source, campaign plan, execution contract and the rules below before the binding validation window.

## Execution order

```bash
python3 docs/research/quartz_origin157_teacher_cache_20261206/analyze157.py protocol
# Complete207 controlled P/PC/Q retimings, then analyze all414 original fits.
python3 docs/research/quartz_origin157_teacher_cache_20261206/analyze157.py fits
# Run research157.py binding --window0 first.
python3 docs/research/quartz_origin157_teacher_cache_20261206/analyze157.py freeze-binding
# Only now run research157.py binding --window1.
# Complete native/external games and shadow studies, then:
python3 docs/research/quartz_origin157_teacher_cache_20261206/analyze157.py report
```

Use the campaign's actual Torch-capable Python environment for commands requiring the research context. The source binding and arithmetic do not require GPU hardware. The root orchestrator owns process scheduling, publication and backup; no other controlled experiments run during fit/retiming/binding cost windows.

## Binding selection is conditional on the supplied workload

The selector maps `(lane, resource, known query horizon)` to a binding scope. It never chooses the workload horizon to make a saving look larger. The known horizons are1,2,8,32 and resources are `fixed_logical` and `cpu`.

For each known horizon, all query outputs (`policy`, `chosen`, `root_value`, `iterations`, `root_visits`) from the fixed-logical window0 cell must match the corresponding `legacy155` cell exactly. Only those scopes are admissible. Among admissible scopes the rule selects the minimum window0 full-cell CPU cost at the same supplied horizon. `legacy155` is always available. Equal costs use the fixed order legacy155, gate, model, model_gate, so a tie keeps the fallback when possible.

The736 window0 source artifacts and every relevant input hash are saved with the immutable mapping in `RUN/analysis157/BINDING_SELECTION157.json`. The freeze command refuses to create a selector after any window1 data/log artifact exists. It can re-verify an existing selector after validation begins. Window1 evaluates the already selected scope at the same known horizon, including negative savings such as a cost regression at horizon2. There is no validation-window reselection.

The deployment entry point `scope_for(lane, resource, queries)` returns a scope and reason. Unknown/noninteger horizons return legacy155. A known horizon without a frozen selector also returns legacy155 with a distinct reason. A frozen choice verifies the analysis/protocol/plan identity and the window0 resource/fixed-logical input hashes that justified that choice; changed evidence raises an error. This avoids re-reading all736 unrelated cells on each query while preserving the selected decision's complete provenance.

## Fit and correction comparisons

The fit section requires23 lanes ×3 seeds ×6 labels=414 completed,48-update fits and414 native/Python inference checks. It binds actual model, gradient-archive and acceptance-ledger identities. It compares PC/P array specs/raw-array hashes, complete final-model bytes and a canonical guard decision projection. Whole guard file identity is reported separately because timing and implementation metadata legitimately differ. The only excluded guard keys are `cpu_ns`, `head_gradient_provider`, `hidden_snapshot_sha256`, `loaded_nonpolicy_bytes_equal`. All outcome/step/scalar/loss/serialized-candidate fields remain in the comparison.

Q/PC is a numerical comparison: it reports exact status plus maximum absolute difference, l2 difference and changed-element count for each actual retained array, and model-byte/guard differences. It is not silently labeled equivalent to PC.

The primary PC/P and Q/PC cost events use the separate207-fit controlled retiming campaign. Every retimed cell must reproduce its original final model, original gradient array bytes and guard semantics. Missing/failed retiming blocks the primary cost aggregation; the original414 timing remains an observational diagnostic after the recorded overlap incident. PC/P cost credit additionally requires exact gradient/model/decision-guard parity across all69 pairs. PC/P heldout learning is retained as a parity control with zero improvement credit.

Paired inner training cost ratios are reported geometrically, both pooled and with equal family weight. The actual-fit timer, lane-invocation CPU and outer waited-process-tree CPU have different, nested boundaries. They are reported separately and never added to each other. `RUN/commands/*.json` is the source of complete process-wrapper costs; retiming's whole-process receipt and external process scopes are retained separately.

## Finite outcomes and family aggregation

For signed outcomes+1,0,−1 and unknown completions, let W,D,L,U be the counts and N their sum. The descriptive completion interval is

\[
\left[\frac{W-L-U}{N},\frac{W-L+U}{N}\right].
\]

It contains every possible assignment of the unknown outcomes; it is not a confidence interval. The displayed gain is its midpoint, not an assertion that unknown games were draws. N=0 yields missing values. Every primary lane/seed has four openings ×two colors=eight games. Byte-alias exclusion removes the entire eight-game seed block; this balance is asserted. Therefore the within-lane game mean is also the equal-seed mean. Completed outcomes must be native terminal signed values with a clean process exit. Censored/error/void outcomes remain unknown.

For learning and cost, seed effects are averaged within a lane. Lanes have equal weight within their family and the six families have equal weight in the overall macro. A missing expected lane/family does not cause renormalization over the survivors: the evidence macro is blocked. Learning/cost intervals with equal endpoints are finite observed point effects, not statistical uncertainty estimates.

External76 starts retain each engine route's rule, process and compute classification. Available-route family summaries are descriptive. They do not become a global matched-compute strength claim: unbounded oracles, measured outside-band calls and zero-opponent-search wins remain visible, and the external diagnostic event is not eligible for weight credit.

The normalized frozen-head, sampled cost-variance and optional coreset studies keep their own targets, consumers, units and actual overhead. Paid teacher acquisition is never added again as replay cost. The C05 seed-unanimous calibration route is linked to its saved rule and selection before test evaluation and exported as a separate CE-in-nats event.

## Machine-readable handoff

Main result: `RUN/analysis157/ANALYSIS157.json`, schema `origin157_analysis/v1`, status `completed`. The concise study table is also written to `RESULTS157.md`.

- `identity`: `analysis_source_sha256`, `protocol_sha256`, `plan_sha256`, `input_manifest_sha256`, `binding_selection_sha256`.
- `inputs`: mapping of portable `ROOT/...`, `RUN/...`, `DATA/...` keys to actual SHA256 values.
- `coverage`: fits414, inference414, native games1104 plus conditional PC/P games, binding cells1472, external starts76, shadow lanes23.
- `namespaces.cost/learning/strength`: dictionaries keyed by explicit event names.
- Each event includes `consumer`, `comparison`, `estimand`, `unit`, `lp_group`, `component_ids`, `evidence_id`, `families`, `macro`, `credit_eligible` and `reason`.
- Family fields are `status` (`observed` or `missing`), `gain`, `lower`, `upper`, `lanes`, `expected_lanes`, `observations`, `unknown`, `alias_excluded`. Macro status is `complete` or `blocked_missing_families`.
- `lp_group` combines only the same consumer/baseline/metric/resource/workload. The four binding rules—three constant scopes and the frozen selected scope—share the appropriate per-resource group. Their component hashes overlap and must not be counted as independent replications.

An evidence ID binds the analysis/plan/input manifest and the exact consumer/estimand/raw components. A new source version alone cannot justify crediting the same raw evidence again; the downstream harness additionally deduplicates the immutable component identity. Strength intervals containing zero receive zero signed strength credit. Source/coverage/identity failure stops aggregation rather than silently reducing the denominator.

## Bounded implementation verification

Eleven local tests passed. They exhaust the finite assignments of unknown outcomes in a small discriminating example, distinguish unknown from draw and empty evidence, check equal-family weighting and missing-family blocking, reject invalid identity paths and immutable overwrite, preserve negative validation effects, and exercise all736 source-bound window0 cells on an isolated filesystem. The latter verifies same-horizon selection, rejection of a cheaper but nonequivalent scope, deployment fallback, changed-input rejection and refusal of a late selector freeze. These controls are not native games or scientific study results.

The independent theory reviewer found the interval, family, known-horizon selection and game aggregation rules mathematically sound under the explicitly asserted seed/color balance. No population performance guarantee is made.
