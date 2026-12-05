# Origin155 analysis review — implementation closure

## Disposition

**A1 and A2 are closed for the exact local source versions below.** The analyzer now binds the original gradient streams and P acceptance ledger to independently reconstructed teacher inputs, frozen sources, and actual model/archive files. The credit builder independently recomputes its scores from raw receipts and rejects the specific derived-data tampering cases identified in the pre-fix review.

This is an implementation review with bounded regression evidence. It does not certify unreviewed scientific results, replay SGD, or replace the complete artifact reconciliation at C09. The reviewer ran no fit, native search, game, campaign, or credit application.

The original local `ANALYSIS_REVIEW155.md` and JSON remain unchanged, with SHA256 `91a710edbd4bd57772e0110246e83f07ae9f5515643d0ce61cc151b641d3ab03` and `20856d7866b023baa711dcef5e7e49acd90e21e44b2ab64b147e7f3f1bfb92b9`. This separate closure preserves that pre-fix record.

## Exact source binding

The following bytes were independently hashed at 2026-12-05T01:15:31.652319+00:00.

| Source | SHA256 |
|---|---|
| `analyze155.py` | `919046a45b4f9b926050049bc98c53d763de7d08bdcdd805b5599e05a559b5d1` |
| `credit155.py` | `533f3ed4f6d9a07482750d9fbe3f2c589c5ead12a6dae4b985cf1e477bf5906a` |
| `reconcile_agent/reconcile_fit155.py` | `02d99f3443b8f9067a6048af8d8afa5d8fab4a0baee0126275321a163a6d5d42` |
| `reconcile_agent/test_reconcile_fit155.py` | `0ce085df2765647cd442e97ab9f2ddf5a48da9b7037d83abb154277f77af1693` |
| `proof_agent/test_credit_reconcile155.py` | `c586b43beec55e2bbbdac94ca7f6b466dcb8d11614a1877a099a9db3860de1fa` |
| `research155.py` | `7a84536aa4adee707717427c73962c0564d990493256343abfe162644251c165` |
| `learning_agent/fit155.py` | `ddfc65a11aae1e253113b1ebe353dcb4812ebba9d70737cf5ade0dd2246739de` |

The NUMERICS and execution-contract identities remain `62c99b6342651aad637024d30657e69fb8a3a15ced42d48f26f63518ae0f5fd1` and `01db18c4378b26c77e9f37412def3c3b1351aff50aceeba97f9b2ec28c63cdfe`. The companion JSON contains exact sizes and all test/fixture/log identities. This closure binds local source bytes; final upload/readback evidence remains the root's deployment responsibility.

## A1 — Original-gradient, P-ledger, and input reconciliation

**Closed in implementation, by independent source review and inspected author test evidence.**

The analyzer reconstructs F/M/G training tensors from the actual teacher file, in frozen training-root order, through the inherited `R.L.tensors`. It independently reconstructs reference gaps and best/legal masks through `R.gap_tensors`. D and P select the G teacher inputs, matching the fit producer. The expected identities are computed from those actual arrays and reference proxies rather than copied from an archive manifest.

For each fit, the caller binds lane, seed, arm, actual PLAN/teacher hashes, the common lane/seed initialization, the final model, actual archive/ledger paths and digests, and the frozen source hashes. It calls `fit155.verify_archive` before `RF.reconcile_fit`; the former verifies every saved array's raw-byte identity, while the latter checks the manifest's semantic relationship to the supplied context and ledger.

The reconciler enforces the completed schema, mode, original-execution capture points, source identities, optimizer constants, initial/final identities, parameter layout, dtype, ordered primary steps, and exact archive array keys. P stream sets follow the recorded execution stage:

| Recorded stage | Base/hinge capture | Direction capture |
|---|---|---|
| Nonfinite observed baseline | None | None |
| Finite baseline; zero base gradient or another pre-direction rejection | Both | None |
| Finite beta; nonfinite computed direction rejected | Both | Retained original direction |
| Direction reaches affine guard/candidate stages | Both | Retained original direction |

This avoids the incorrect blanket requirement of 48 directions. The reconciler checks per-step and total backward calls, forward-row counters, candidate roundtrips, serialization/deserialization counts, and accepted/effective/byte-changed correction counts. In a completed fit the serialization identity is `2 + 2*P_attempts + 2*candidate_roundtrips`: initial/final serialization, baseline plus final copy/fallback for each attempt, and the two candidate roundtrip serializations.

Accepted P rows must satisfy the recorded negative CE/hinge slopes, positive curvature, exact frozen step cap, baseline and reloaded-candidate finite-mask checks, serialization/nonpolicy invariants, actual base/hinge nonincrease, and value-MSE equality. Rejected rows require exact all-parameter fallback. The last accepted candidate or rejected baseline hash must equal the actual final model hash. These remain **local checks against the current P post-base checkpoint on the same training batch**; they do not imply final heldout or P-versus-G dominance.

Actual stored-policy bytes and proxy identities remain exact. Only the four mass-summary diagnostics allow the explicit float64 reduction allowance `8*eps64*(actions+rows+1)*max(1,max_mass)`, accommodating NumPy/Torch reduction order. The diagnostics must be finite and nonnegative; target renormalization remains false. This does not change training or the correction rule.

### A1 test evidence and its boundary

The author ran **14 tests, all passing in 0.166 s**, with exit code 0. The reviewer read the source, receipt, green log, and legacy failure log and independently verified their hashes; the reviewer did not rerun those tests.

The tests cover omitted/duplicate/reordered streams, legitimate variable P stages, fabricated zero-gradient directions, each execution counter, source/input/proxy/optimizer/model identities, array shapes/dtypes/order, accepted guard and mask flags, rejection reason/fallback, and mass-diagnostic tampering. The corrected missing-direction witness constructs a self-consistent synthetic truncated NPZ, passes the actual `fit155.verify_archive`, and rebinds the wrapper archive path/SHA/bytes/raw-array size and expected archive context. Only then does the legacy primary-only checker accept the missing direction while the new reconciler rejects it. The legacy rejection expectation consequently fails as intended; this is not an archive-format rejection.

Three cached actual metadata cases exercise producer compatibility: tictactoe F, tictactoe P with 48 accepted corrections, and chess P with 42 accepted and six observed-base-increase rejections. These cached cases establish schema/count compatibility, not independent reconstruction of their original teacher arrays or NPZ payload verification. A separate explicit NumPy fixture checks independently supplied tensor/mask/proxy identities and nonunit stored target mass. The production caller supplies the missing independent reconstruction when actual analysis runs.

Authoritative v2 verification receipt SHA256: `5a28772324b4768b71549f5157a665698bf943f6b6141c57ea1d57c8804ccd1a`. The author summary is `e72419930bd0071930dba55a79032ec30c8d72462f9f6d5d389e7929df390724`.

The earlier v1 witness shortened the direction step list but retained stale leading array lengths. It demonstrated only the isolated primary-only check gap because the real archive verifier would already reject it. That weaker evidence is superseded. Its receipt and author report remain preserved; the reviewer's initially written closure draft remains byte-for-byte under `proof_agent/history/ANALYSIS_REVIEW_CLOSURE155_pre_archive_witness.md` and `.json`. The companion JSON identifies their hashes and the precise limitation. The correction changed tests only; the reconciler source and A2 regression evidence are unchanged.

## A2 — Raw score recomputation and exact credit population

**Closed by independent source review and reviewer-executed old/new regression.**

The current credit builder binds the exact RESULTS, analyzer, and reconciler hashes in `metrics.score_source`. It preserves the semantic credit context, prospective routes, clipping, and repeated-credit rules. Existing matching evidence must retain the same metrics identity.

For cost credits it checks the exact planned row population, reads SHA-validated completed raw cells, verifies their context/arm and all-in CPU identity, recomputes ratios and log ratios, and reconciles lane/family macros, the pooled geometric ratio, and both window summaries. For learning credits it checks the exact lane/seed population and 92 raw identities per context, recomputes all three heldout deltas and aliases, and reconciles the aggregates. Strength credits require the exact planned game IDs/specs and equality of raw game summaries with RESULTS. The final population is 17 proposals and 5290 context-qualified components.

The scientific score formulas, alias/censor convention, family weighting, and CPU estimand are unchanged. The full count is a provenance count, not an independent sample count.

### A2 observed counterexamples

The authorized local test executes the old and current `build_credits()` implementations with in-memory raw receipts. It uses the actual source definitions of the aggregation/spec helpers, without importing scientific execution modules. No real RUN artifact or harness is written. The mandatory population sizes are synthetic; their outcomes are not scientific data.

| Fixture change, with raw artifact hashes fixed | Old credit source | Current credit source |
|---|---|---|
| Unmodified complete fixture | Accepts 17 proposals / 5290 components | Same scores and semantic contexts; accepts |
| RESULTS cost macro increased by 0.125 | Accepts; credited score changes by -0.125 | Rejects at numeric reconciliation |
| One pair log2 CPU ratio increased by 0.125 | Accepts | Rejects at raw-ratio reconciliation |
| One learning seed row replaced with a duplicate | Accepts 17 proposals / 5288 components | Rejects the incomplete population |

The exact old source, SHA256 `1608152905501d5fc581eadaa2cd4d46d157125601bb9b7670830d2f211a69ed`, is embedded and hash-checked in the regression file. The final integrated-source run passed **4/4 tests in 1.399 s**, exit code 0. Current credit source bytes were unchanged during the run. The companion JSON preserves the observed output and exact source identities.

The final test-only portability change discovers the science directory either beside the test in a flat restored checkout or one directory above the local review folder. It prefers the flat reconciler path and otherwise uses the local `reconcile_agent` path; it creates no helper copy. The same four cases were rerun once after this change. The exact preceding test and closure bytes are preserved under `proof_agent/history/*_before_flat_layout.*`, with identities in the companion JSON. Scientific/analyzer/credit/reconciler sources and the corrected A1 evidence are unchanged. The reviewer checked the flat-path selection statically; execution of the flat deployment remains part of root restoration evidence.

## Remaining evidence boundary

No unresolved implementation blocker remains from A1/A2 in the reviewed versions. Complete actual populations, every original archive's readback, final uploaded source identities, and scientific result interpretation still require the root's C09 reconciliation. These are pending result/deployment checks, not results established by this static review.

No science source, RUN data, existing fit, raw gradient payload, or credit event was changed by this reviewer. Written files were limited to the authorized synthetic test and reviewer artifacts. The original pre-fix report remains preserved.
