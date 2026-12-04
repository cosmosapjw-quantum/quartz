# Origin153 research driver independent review

Reviewer: `mcts_theory`. Date: 2026-12-04. Scope: read-only review of the root-owned `origin153_build/research153.py`, with the remote Origin153 `EXECUTION_CONTRACT153.json`, `NUMERICS153.md`, `THEORY153.md`, and the actually imported `learning152.py` helpers. No native source writes and no training, game, or cost-panel reruns were performed.

Latest inspected driver SHA-256: `06cb72396a23ff879c750104aa61db0ba4e5d5865f83447e772807d8ff186dcf`.

## Outcome

The selected four-arm experiment matches the mathematical contract: F/L isolates exact lazy reuse at fixed logical work; P/R gives both sides the same root-inclusive physical-forward cap and logical safety cap. Training uses one common high-budget reference. Known prior panel exposure and finite descriptive inference are correctly declared. The main concrete issues discovered during review were sent immediately to the root; the root has already corrected the budget validator, frozen-model guard, process-start timing, reference/fit cost records, and fit-resume source linkage in the latest inspected source.

One small pre-C06 resume defect remains at this source identity: an existing failed cost-cell JSON is returned as `reused=True` without checking its `status`. Reject failed rows as reusable completion evidence; preserve them as failed attempts. The complete native and scientific runs remain the implementation team's execution obligations.

## Findings and dispositions

### DR1 — terminal spelling and underfilled budget acceptance: corrected and locally checked

The initial driver accepted physical stop reasons including `terminal`, while the native implementer confirmed the endpoint emits `native_terminal`. A forward-descendant context that ends the game would therefore fail the driver. The old fixed-logical validation also accepted `iterations=0` at requested B=16, and physical validation accepted a `physical_evaluator_cap` reason even when the physical count was zero.

The corrected validator now distinguishes terminal roots; requires zero terminal iterations/visits/calls with `native_terminal`; requires exactly B iterations and `logical_iteration_cap` for nonterminal F/L; and matches P/R stopping to either physical count B or logical count 2B. It retains the root-inclusive identity `root_evaluator_calls + iteration_evaluator_calls == evaluator_calls == physical_budget_used`.

A lightweight AST-isolated check executed the actual corrected `validate_search` with six synthetic accounting records. `L.same_state` was stubbed to isolate budget arithmetic; this is not a native test. The corrected function rejected fixed nonterminal zero-work and physical-cap-without-cap records, and accepted a native-terminal record, a B=16 fixed trace, a root-inclusive physical P=16/L=15 trace, and an all-cache P=0/L=32 safety-cap trace. Exit code was zero. The validator snapshot SHA during this check was `1a61f9997a3cdf20ace230013bb9a9b1cf798a7bb52b3a93213f9dff1fc484fe`; the subsequently inspected changes concern other reviewed sections.

Native endpoint confirmation: the new arms are intentionally routed through the existing `--state152` endpoint. Inheriting that command from `L.Native.__init__` is therefore correct, not an endpoint bug.

### DR2 — frozen model input guard: corrected by inspection

Initially `guard()` checked the binary, contract, panel, driver and helper hashes but did not check current frozen-model files against `PLAN153.json`. Per-search before/after identity detects mutation during a call, but does not detect a model replaced before the call while the frozen plan remains unchanged.

The latest source iterates over the plan's frozen-model identities and compares each current file SHA. Native calls separately check exact model byte count, native digest and digest-kind, action dimension, and pre/post client identity. This closes the reported frozen-input gap for a staged run. This is source inspection, not a deliberate mutation of user models.

### DR3 — full client/native cost records: substantially corrected

The initial game timer began after `Native(...)`, omitting process-launch client work and launch wall time. It now starts before native construction. Native work is measured by the inherited per-child `wait4` receipt, avoiding a cross-thread global child-usage subtraction.

The initial reference-teacher record retained native CPU only; it now includes surrounding client CPU and all-in CPU/wall fields. The initial fit function discarded the structured native inference/epoch receipt and only preserved optimizer-substep costs. It now records a lane-wide attempt with full client CPU, native inference/epoch CPU, total CPU/wall and a scope statement. Each attempt is saved separately and cumulative attempt cost is retained, so a resumed fit does not erase earlier paid work. Optimizer timing is correctly described as a subset.

Residual accounting scope detail: `game_one` still computes model identities and reads fit receipts before starting its current timer. Thus its `allin_cpu_ns` includes the game protocol, native process, search and subsequent checks, but excludes that initial model-preparation work. Move the timer immediately after the existing-result early return if the intended label is complete game-client work; alternatively state this small excluded preparation scope explicitly. This does not invalidate the per-process wait4 accounting or the P/R stopping design.

### DR4 — resumed fit provenance: corrected by inspection

The initial resume branch checked plan SHA and final model bytes only. The latest source additionally matches teacher SHA, initial-model SHA, lane, initialization seed, arm, update count 48 and completed status. This preserves the link between each of the 184 expected fit receipts and its actual target dataset, initial state and stored final weights.

The ordinary new-fit path calls actual full-batch CPU Torch SGD for 48 updates, checks nonzero changed parameters, exports the resulting weights, checks native inference correspondence, evaluates the common heldout reference, and writes gradient/update receipts inherited from the actual-fit helper. It does not manufacture a fit by renaming an old model.

### DR5 — failed cost cell reused as completion: still open in the inspected source

Current code starts `cost_one` with an existing-file branch equivalent to:

```python
if path.exists():
    assert read(path)['plan_sha256'] == sha(PLAN)
    return {'id': cell['id'], 'reused': True}
```

But the same function writes the final cell path with `status='error'` on a caught runtime/implementation failure before raising its final assertion. Rerunning the cost stage then silently treats this failed cell as reused. `analyze()` eventually rejects it, but the intermediate cost command can report successful completion without executing or rejecting that failed cell.

Minimal fix: load once, verify its expected cell identity and plan, and require `status == 'completed'` before returning reused completion. Preserve a failed record and either fail explicitly pending a new attempt or route a deliberate retry to a distinct attempt record; do not overwrite the failure invisibly. This is a concrete resume-path defect, not a request to expand the test campaign.

## Scientific-design checks that found no additional blocker

### Exact F/L control

The teacher loop obtains three searches per arm/root (two paid warmups and a final target). It compares F and L target dictionaries for each training root. These targets include native input features, typed legal actions, fresh visit counts, normalized policy, value and target type. The fit loop initializes the same network seed, deep-copies it for each arm and requires F/L exported model-byte equality for each seed. Cost analysis separately compares every corresponding F/L query's policy, chosen move and root value. The common native tests remain responsible for trace-level/bitwise and dormant-cut ownership cases.

### Actual fit and heldout counts

The parent panel was directly inspected: 23 lanes, each with 32 train, 8 calibration, 8 test and 2 play roots. It is copied byte-for-byte and validated by `L.validate_panel`, which checks state-bound keys and full/feature/available-semantic alias exclusions within each lane. The driver declares that this was used in earlier research; it does not present it as a blind new benchmark.

The fit count is 23 lanes x 2 initialization seeds x 4 arms = 184 actual fits. Each arm trains on 32 targets generated at cap 32. Calibration/test targets are each produced once by `fresh153` at cap 128 without warmups, then shared across all four trained models. That avoids arm-dependent reference labels. Fixed final update selection avoids hyperparameter selection on the test score. The 128 cap is a logical-search cap and should remain labeled that way.

### Cost-panel size and pairing

There are 23 lanes x 4 contexts x 3 caps x 4 arms = 1,104 cost cells. Analysis makes two comparisons per lane/context/cap, L/F and R/P, hence 552 paired lifetime comparisons: 276 per comparison. The 1,104 cells must not be described as 1,104 paired comparisons. A pair may contain two or eight corresponding query traces depending on context.

Mode order is rotated deterministically across cells. Independent native processes and per-child CPU receipts support the declared finite descriptive cost comparison. These are not independent random samples for an unimplemented confidence interval, and the driver correctly avoids such a claim.

### Native games and aliases

There are 23 x 2 openings x 2 initialization seeds x 2 candidate colors = 184 weight games; both players use `physical153`, with R-trained versus P-trained weights. Search games use the same frozen evaluator and P/R search: 23 x 2 openings x 2 colors = 92 games. All weights in a weight match are tied to completed actual-fit receipts and matching final SHA.

Byte-identical P/R weight pairs remain null controls and are excluded from independent strength credit. Search games are not excluded merely because evaluator bytes match, since evaluator matching is the intended control and the algorithms differ. Game histories record encounters with train/calibration/test state keys; this must remain visible when discussing generalization.

### Censoring and macro scoring

Native rule-terminal outcomes alone produce W/D/L. Timeout, wall/ply truncation, execution error and the inherited Japanese void condition leave unknown outcomes. A nonzero process exit after an apparent terminal clears the terminal credit. The inherited counted-evaluation helper distinguishes known answered calls and unknown in-flight calls.

`bounds()` computes [(W-L-U)/N, (W-L+U)/N] over all eligible planned games, preserving unknown outcomes. Empty eligible families get [-1,1]. Family means then form macro completion bounds. These are completion intervals, not confidence intervals. This matches the frozen statistical contract.

## Release recommendation

Close DR5 with the single resume-status correction. Keep DR3's exact timer scope explicit or move its start before model preparation. The corrected source otherwise supports proceeding to the planned C06/C07 execution without adding a broader review or repeating unchanged native tests. Report actual result counts, raw identities and measured resource totals after execution; this review does not pre-authorize any scientific improvement claim.

## Verified final addendum — findings closed

The root's final local patch was independently reread. Driver SHA-256: `e47067a6c0a6a8d0a36d29c4136336c326b9bf90f6bd67c040eb8e820057bcc3`.

- **DR5 closed:** existing cost files now require `status == 'completed'` before reuse. A prior failed cell is explicitly rejected and retained for inspection or a deliberate new attempt.
- **DR3 residual timer scope closed:** `game_one` now starts its CPU/wall timers immediately after the existing-result early return, before model identities, fit-receipt checks and Native construction.
- The teacher lane now records complete generation client CPU plus each native process CPU exactly once, including the common reference process. Per-arm/reference subcost records remain separate decompositions rather than being added again to that complete total.
- The fit lane retains complete attempt CPU and native inference/epoch process receipts; strict teacher/initial-model/lane/seed/arm/update/status resume checks remain present.

This addendum supersedes the earlier unresolved DR5 and residual DR3 statements. **No open driver-review blocker remains for this inspected source and the declared C06/C07 scope.** Verification here was targeted source inspection; unchanged native/scientific experiments were not rerun. The report's cost count remains 1,104 cells and 552 paired lifetime comparisons.
