# Origin158 harness and analysis-adapter independent review

Date: 2026-12-06, Asia/Seoul. Reviewer: theory158; implementation owner:
literature158. This was a read-only source review. The reviewer wrote only this
receipt and its identity record; no inspected implementation, scientific raw
data, published stage, or experiment was changed or rerun.

## Verdicts

**Specification axis: looks good for the reviewed source/control scope.** The
implementation preserves namespace/unit-compatible Origin157 priors, separates
fixed96 and CPU-limited resource contexts, admits only declared current consumers,
retains all 1,111 historical contexts without upgrading old failures, and does
not count inherited events or source aliases as new independent observations.
The six concrete review findings below are closed in the identified sources.

**Code-quality/correctness axis: looks good for the reviewed paths.** Event
identity, correction, source-alias handling, replay validation, and CPU-threshold
binding have explicit guards and focused regression controls. No remaining
blocking mismatch was found in this scope. This verdict is not a statement that
the scientific estimands establish population effects or the original P2 goal.

**Actual campaign integration is pending.** The control tests use labelled
synthetic panels. The review does not assert that C08 has materialized the actual
campaign summaries, that an exact replay of those summaries has succeeded, or
that the separate prospective head-deployment adapter extension is complete.

## Reviewed identities

Paths below are relative to `work158/literature/`.

| Source | SHA-256 |
|---|---|
| `harness158.py` | `221289b1ea11517e4f0fd26b095237576b4b370a17a1522bd1c6682e0f4d7f31` |
| `analysis_adapter158.py` | `11854012fe959184ff6704078172c11a1e85aa0c0ad342712b1bd3b6bf9ee3aa` |
| `test_harness158.py` | `9dd7a723befa6a288f8ac61b481c174874f00eb84151d52a16384b36bbfb299c` |
| `test_analysis_adapter158.py` | `64bf5ee888c827f32f07dff41325c06f7a9422bd0939ff82d223b4582ec2d4c7` |
| `HARNESS_LOCAL_VERIFICATION158.json` | `82a9546e254e327874cd3bb46e41e04f2cc9c266a9a12141e4299a780220a818` |

The original reviewed implementation identities were
`fa4a57969d437441ca54b5768785eaf92edc73dbd77f4d18925f843e669a2c55`
(harness) and
`ed14f94d4227934fd01be254eca90e101a9599653fa3809e22d881a7b623e539`
(adapter). The amended identities above were independently read back with
`sha256sum`; the reviewer inspected the actual revised functions and controls.

## Findings and closure

| Finding in the initial sources | Closed behavior in the amended sources | Verification boundary |
|---|---|---|
| Exact replay verified immutable snapshots but could ignore damaged current canonical output copies. | `run()` verifies both archived outputs and the five current canonical copies against the same identities before reporting exact replay. Drift is rejected without automatic repair. | The end-to-end control changes every canonical copy, checks rejection, then restores its fixture; first-creation cost and receipt bytes are preserved on true replay. |
| Events with the same namespace/unit/context label but different resource or workload contracts could be averaged together. | `typed_priorities()` binds one resource-plus-workload digest to each admitted namespace/unit/context and rejects incompatible contracts. | Controls independently mutate resource and workload contracts. Fixed96 and CPU-limited contexts remain separate. |
| An identical-content path alias supplied on replay was discarded; a changed semantic role could be silent. | Same-event aliases merge into the persistent raw-component ledger. `component_bindings()` distinguishes path aliases from component-ID/role/content bindings; semantic changes require an explicit correction. | Controls retain both paths with one event and no new admission, and require correction for a changed role while preserving the superseded record. |
| `credited_*` naming confused admitted supporting bytes with positive performance gains or independent trials. | `admitted_support_*` explicitly includes positive, zero, and negative scores; signs are reported separately and independent replication counts remain null. | Source inspection and updated admission/shared-baseline controls. |
| A hashed CPU-budget artifact was not semantically linked to the actual requested threshold. | `bind_head_resources()` recomputes each input's budget from the three fixed uniform4 whole-child observations; checks immutable input identity, both paired invocation cells, requested budget, cap, update count, stop reason, weights, measured CPU, and threshold difference. | The earlier accepted fixture could use B=.09 instead of the calibration B=.1. The amended fixture uses an independent calibration/input/invocation graph and rejects altered calibration, invocation budget, and paired threshold difference. |
| The generated engine-input manifest was omitted from verified adapter source provenance. | `build_analysis()` includes `engine_inputs`, frozen engine/head contract and producer identities, and places engine-input SHA in engine workload contracts. | Revised source inspection; actual campaign materialization remains the integration check. |

## Retained scientific semantics

The inherited scheduling prior is a declared `.25` mean over direct Origin157
parents with the same namespace and unit. Missing compatible evidence has an
explicit zero fallback. The 22 Origin157 events remain historical evidence;
their new-Origin158 event credit is zero. Global lineage priority remains a
separate field. These quantities are scheduling heuristics, not Bayesian
posteriors.

Current empirical events are deduplicated by scientific identity and raw content;
summary rewrites and display-key renames do not make trials. Shared baseline
components stay visible. A correction supersedes rather than adds to an active
observation. Deferred candidates keep their observed stage and receive admission
once. All 1,091 inherited contexts and 20 final Origin157 candidates are retained,
including their previous failures and payloads; no universal historical rerun or
semantic validation is asserted.

The adapter recomputes finite-panel arithmetic using observations within seed,
seeds within lane, lanes within game family, and equal family weights. Fixed96,
CPU-limited head training, full-network48 training, named512 root proxies, native
transfer, and external diagnostics remain separately typed. The primary context
selects a named finite observation, not a population confidence statement.

Model-byte aliases in J/F learning remain explicit actual zero contrasts. In
root/transfer estimands, byte aliases do not become nonnull student evidence.
Same-model memory/fresh search remains an intentional valid search contrast.
The named512 root quantity stays a reference proxy with no asserted true-value
error bound. Incomplete native outcomes retain bounded completion ranges;
cycle/void utility remains undefined and cannot gain strength credit. External
routes remain diagnostic. None of these paths promotes the original P2 claim.

## Executed controls and review method

The owner's identity-bound local receipt reports the actual command
`python3 -m unittest -v test_harness158 test_analysis_adapter158`: **26 tests,
exit 0, OK, 1.065 s**. It preserves prior failure observations: four targeted
tests with nine failed assertions for replay/context/alias semantics, then one
targeted budget test with three failed assertions. The earlier unchanged suite
had 22 tests, exit 0. These are source/accounting controls and contain no new
scientific outcomes.

The reviewer inspected the fixtures, changed functions, consumer mappings,
prior transport, mutation retention, event scoring, actual producer field names,
and revised source identities. The reviewer did not rerun an already-passed
unchanged suite or any primary training/game/performance workload. No additional
test or scientific rerun is requested by this review.

## Handoff

Root may integrate these exact sources and perform the already-authorized actual
C08 materialization and exact replay once the real summaries exist. The
materialization receipt must identify those actual inputs and output bytes. The
separate P01 head-deployment producer/adapter extension needs its own scoped
review; this receipt grants no implicit coverage to that extension or later
source changes.
