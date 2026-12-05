# Origin158 deployment adapter and cost-snapshot independent review

Date: 2026-12-06, Asia/Seoul. Reviewer: theory158; implementation owner:
literature158. Read-only source/control review; no primary experiment and no
already-passed unchanged test suite was rerun.

## Verdict

**Specification and code-quality axes: looks good for the identified source and
control scope.** The new R03 deployment consumer keeps its fixed96 and CPU-limited
root-proxy contexts separate, preserves model/null/reference identities, and uses
the same 184 historical-current reference queries without asserting independent
reference replications. The observed cost-snapshot/replay defect and duplicate
receipt-cost issue are closed. No unresolved blocker remains in this scope.

This is not a pass for actual C08 materialization, actual deployment performance,
terminal strength, original P2, or universal source semantics. Those need their
own actual campaign/receipt evidence.

## Source identities

All paths below are relative to `work158/literature/`.

| Source | SHA-256 |
|---|---|
| `harness158.py` | `b85f6dcd5726abea081f6a4ffa711b36247c3349461bef488dfdbb109291a9ef` |
| `analysis_adapter158.py` | `c892ac1a0a88b624b5c6c3ff6647d069d30b6b9e7ce3aeebe5c3c9d2c51ce75b` |
| `head_deploy_adapter158.py` | `6e21d3cd5d4e4974063b1f269c8879e321c95631f5ba2dc7b02bd15333f01276` |
| `command_snapshot158.py` | `a3fd835ec1b908a231c6dd6447f585499a169eb9661ebd439d1bf574f742b418` |
| `test_head_deploy_adapter158.py` | `c903fab50d8d9c97a97eee7052e1ff53d2429d7c6f335783c931bb248f07ed1f` |
| `test_command_snapshot158.py` | `093635c389c929fd492e863e5952863486f3224376e307d7f83b71c9aff2bc13` |
| `HARNESS_LOCAL_VERIFICATION158.json` | `627f84673441ed05ac9f4b7292e37fb93a59d6ea7586b883380c0ed29215f4e4` |

A direct byte-level check removed only the new
`head158:cv_adaptive1_deployed_root -> N158-R03` mapping line from the amended
harness and recovered the previously reviewed harness SHA
`221289b1ea11517e4f0fd26b095237576b4b370a17a1522bd1c6682e0f4d7f31`.
Thus the new consumer registration does not silently alter the previously
reviewed prior, event-deduplication, score, replay, or historical-retention code.

## Inspected consumer semantics

The adapter connects each paired root record to the actual window0 CVadaptive/U4
head receipt and final weights; the deployment receipt must equal the bound
model-manifest cell. Lane, family, seed, resource, arm, model bytes, initial model,
and exported metadata are checked. Non-policy parameter identities must be
unchanged, the stored cast contract must be the single binary64-to-binary32
projection, and native inference errors must be finite and at most `2e-5`.

The 2,208 consumer records, 1,104 paired roots, 276 models and three paid horizons
are typed and counted separately from 184 reused references. The new root
comparisons carry the same named-reference identity group as the original root
events, preventing their interpretation as fresh independent reference evidence.
All-pair, nonnull, and byte-alias panels are retained; alias-only clock changes
cannot generate student-improvement credit. A nonnull panel missing any of the
six families gets zero scheduling score. Empty nonnull panels are diagnostic.

The hierarchical aggregation is roots within observed seed, seeds within lane,
lanes within family, then equal families. Null exclusion can remove an entire
model/seed cell; the scored estimand explicitly conditions on nonalias pairs.
Positive and negative outcomes remain separate in `head_deploy_fixed96` and
`head_deploy_cpu_limited`. The namespace remains `root_proxy`, with no asserted
true-score error bound or terminal-strength interpretation.

Preparation, root queries and summary each require a successful complete-command
receipt bound to the prospective launcher, argv file, producer source and engine
plan. Failed and repeated attempts remain in the cost sum. The deployment cost
sum is a subset of the overall scientific command cost; nested model/lane/query
timers and shared reference acquisition are not added again.

## Concrete findings and closure

The initial main adapter globbed all live complete-command receipts whenever it
rebuilt analysis. A later harness/review/restore receipt could therefore change
the analysis signature despite unchanged scientific inputs, defeating the
intended byte- and first-cost-preserving exact replay. The owner reproduced this
using the original live-glob block: its scientific input set grew from one to
two after an unrelated later review receipt.

The amended implementation freezes `SCIENCE_COMMAND_SNAPSHOT158.json` once,
after every declared scientific phase closes and before C08. It records an
explicit phase contract, successful-phase requirements, the exact member
path/SHA/byte identities, cutoff metadata, writer and engine-plan identities,
and derived totals. Consumers load only these members; later folder contents
are deliberately not inspected. Repeating the freeze call validates and returns
the same snapshot. The root caller is responsible for honestly declaring the
closed boundary and complete phase set; the function does not infer that no
future scientific command can occur.

The review also identified that byte-identical receipt copies could be summed as
additional cost. Snapshot creation and consumption now reject duplicate SHA or
path identities; the deployment subset independently rejects duplicate receipt
SHA values. Distinct failed/repeated attempts remain distinct receipts and stay
paid. Mutating an existing snapshot member's bytes is rejected.

## Executed control evidence and handoff

The owner's identity-bound receipt reports actual execution of
`python3 -m unittest -v test_harness158 test_analysis_adapter158 test_head_deploy_adapter158 test_command_snapshot158`:
**31 tests, exit 0, OK, 2.257 s**. The reviewer read the actual fixtures, revised
code and receipt; these are accounting/schema controls, not performance trials.

The new temporary-file control verifies that a later receipt leaves the loaded
snapshot and replay bytes unchanged, a modified old member is rejected, failed
and repeated attempts stay paid, and same-content aliases are rejected at both
freeze and load. The deployment controls preserve opposite resource-score signs
and reject wrong head/reference/non-policy/inference/cost bindings. No extra
unchanged-suite rerun or scientific rerun is requested by this review.

Root may integrate these exact sources, freeze the explicit scientific phase
snapshot at the closed boundary, then perform actual C08 materialization and
exact replay. Later review/restoration costs remain separately recorded. Any
actual schema mismatch remains an integration result to preserve and repair;
this source/control verdict does not replace that check.
