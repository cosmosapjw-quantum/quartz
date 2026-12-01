# Origin101 independent C09 code and scientific review

## Decision and reviewed identity

**Decision: pass_scoped.** The native frozen-head implementation, explicit split-guard policy, prospective game analyses, measured-cost experiment and once-only MathHarness update satisfy the declared Origin101 research contract. The two concrete findings below were corrected and checked. No blocking finding remains within this scope.

Reviewed C08 head: `ae26751bc1d4dd37db35b862ec4951cc85a6a4ae`, on `research/quartz-origin101-native-20261201`. Scientific native-source/binary reference: C06 `c48230162633a92be54b263d2d663e357f4dcefc`. Comparison base: `409efc35a4dbc7f94d221257ab9b6cf9c580d779`.

This was one bounded independent review by a reviewer who did not author the production implementation. The reviewer read all five modified Rust paths, the Python adapters, freeze/plan/audit/weight/timing programs and raw evidence. Reviewer mutations were confined to this report and `RUN/review_code101`; the reviewer made zero evaluator calls, launched no games and changed no production source, model, weight, Git commit or published branch. R06's completed mathematical review was reused for unchanged propositions.

This decision supports C09 completion and the already authorized C10 research handoff. Repository-wide CI remains failed at its Python formatting/parser gate; no production default or main-branch promotion follows from this decision.

## Findings and closure

| ID | Severity and domain | Concrete evidence and impact | Correction and closure |
|---|---|---|---|
| C09-01 | Minor, provenance | `VERIFICATION101.json` described the 168 multi-game preflight queries / 5,468 calls as old-root work. Actual `multi101.py::smoke` selects fresh `MULTIPLAN101` jobs 0 and 4 in each lane. | Corrected non-frozen labels and implementation wording. `PROVENANCE_CORRECTIONS101.json` binds before/after hashes; the earlier C06 version remains in Git. Independently compared all smoke jobs with the actual fresh plan. These are prospective root-only diagnostics, with zero full prefreeze games. **Closed.** |
| C09-02 | Blocking for C08 execution, implementation | `timing101.py::one` originally read only `prefix87.paths`. The Python full-callback response stores paths in `prefix87.trace[-1].paths`. Raw fixture seed 41, history `[6,24,20,27]`, PAID_PRIOR, cap 1 therefore produced an artificial signature mismatch: `[]` versus `[[0]]`, although both actual searches used `[[0]]`. | Added the explicit `timing_adapter101.py` execution adapter while retaining the frozen original source and plan. It fills the returned receipt's path view after the original measured CPU/wall values have been recorded. Actual self-test covers this cap-1 state and a proof bypass, and the complete 2,688-query timing raw stream now has matching signatures. **Closed for the documented adapter entry point.** |

The original timing source remains preserved as frozen evidence. The reproducible timing command is the documented adapter command, not the unadapted frozen entry point. No search, score, cache, call, timing-value or case-selection change was required. The adapter self-test's initial erroneous expectation that a proof receipt's declared cap must be zero was separately preserved and corrected to the actual invariant, zero visits and empty paths; this was a test expectation repair.

Closure evidence: `TIMING_EXECUTION_ADAPTER101.json`, `RUN/timing101/ADAPTER_TEST101.json`, `RUN/review_code101/TIMING_PATH_FINDING101.json`, `PROVENANCE_CORRECTIONS101.json`, and the independent checks below.

## Independent execution and evidence

The independent programs use standard Python/NumPy, direct recorded-history OpenSpiel replay and their own feature/statistical calculations. They do not import the project scorer, analysis helpers or production auditors to obtain the expected answers.

| Check | Actual result | Evidence |
|---|---|---|
| Initial frozen identity, native receipts, independent features and main games/statistics | Exit 0, 6.21 s; zero evaluator calls | `RUN/review_code101/independent_pre_c08_check101.py`, `PRE_C08_CHECK101.json`, `PRE_C08_CHECK101.log` |
| Original Git bytes, family exclusion and observed CI evidence | Completed; zero evaluator calls; unchanged dependency evidence reused at closure | `RUN/review_code101/PROVENANCE_CHECK101.json` |
| Final multi-game replay, censor analysis, timing schedule/statistics and MathHarness arithmetic | Exit 0, 1.69 s; zero evaluator calls | `RUN/review_code101/independent_closeout_check101.py`, `CLOSURE_CHECK101.json`, `CLOSURE_CHECK101.log` |

Both arena freezes were hash-verified at initial review and at final closure: 168 main-freeze entries and 44 multi-freeze entries, with overlap permitted between manifests. The five native sources, projected coefficients, native wrapper and immutable binaries match `BINARY101.json`. The Origin100 model and reference-module bytes also match the base Git blobs.

The read-only check commands used the generic environment at `/home/cosmosapjw/quantum/research/quartz_multigame_assets_20261130/venv/bin/python`, with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`. Full scripts, input identities and computed checks are retained beside their outputs.

### Native implementation and finite numerical contract

The source trace preserves the intended controller separation:

- `k47_nn.rs::origin65_inner` still uses the unchanged GEOM decision for acquisition and stopping. The new readout is applied only after GEOM stops.
- The k=0 typed snapshot is saved. PC_ADD/PC_JOINT auxiliary features use that initial state; current observations supply observed returns and residuals. The PAID_PRIOR vector does not consume auxiliary predictions, so their omission is algebraically consistent.
- Every proof-safe action remains eligible, including n=0 actions. Missing returns retain their explicit observation indicator and residual convention.
- The frozen projection uses `beta=M*[1,-0.16]` and the inherited DIAG_LCB covariance rule. Neither fitting nor a change to stored P is introduced.
- Default external requests use the effective readout discount as before. Explicit H50 uses guard discount 1 and readout discount 0.5. The purchase loop, forced arm order and evaluator calls do not depend on the readout discount.

The independent checker read all 759 historical policy-context records: 253 unique checkpoint/history contexts times three heads. It matched reference, compact and audited move/cap/visit/cache/path quantities and exact full-prefix snapshots. Of these, 228 are active head-context records and 531 are proof bypasses. All 683 original actor occurrences map to these records: 211 active and 472 bypass occurrences.

Independent feature construction and frozen-head scoring agreed on every active recorded choice. Across the 228 active head-context records, 8,595 safe-candidate occurrences were retained, including 8,544 unvisited candidates. There were 51 stage-1 head-context records with distinct initial/current statistics. The maximum independently reconstructed selected-score difference was `2.0816681711721685e-16`.

The same independent construction checked all 154 fresh active candidate roots—51 PAID_PRIOR, 51 PC_ADD and 52 PC_JOINT—with maximum score difference `1.1102230246251565e-16` and no move mismatch. Historical and fresh stopped readouts in these trajectory fixtures occur at stages 0 or 1. Later-stage compatibility has source/formula support; these actual trajectory fixtures do not add observed stage-2/4 coverage.

The fixed 1e-10 guard and reference fallback are an observed-workload engineering contract. R06's conditional enclosure theorem is correctly distinguished from a uniform floating-point certificate. Exact tie/base priority, near-tie refusal, forced reference transport and the scaled-rounding counterexample remain covered by the retained native tests and boundary evidence. The actual 31-test focused log and its hash were checked; it was not accepted solely from a manifest's PASS field.

### Same-state split guard and actual multi-game evidence

The final checker independently reconstructed every recorded generic pair's guard interval, readout interval, buy/skip decision, post-batch values, selected action and physical-call difference. At all 56 registered multi-game roots, D100 and H50 had identical initial root statistics, acquisition costs and purchased statistics: 50 purchased pairs and 6 skipped pairs. These are same-state observations supporting the conditional local cost statement.

The prospective multi-game stream contains exactly 504 registered games in 14 locked shards: 10,273 played moves, 316,862 game evaluator calls, 491 terminal outcomes and 13 censored chess games. Another 10,486 calls belong to the 336 registered root-diagnostic queries and are not game outcomes.

Every recorded multi-game action and endpoint was replayed directly through the frozen OpenSpiel rules. The independent analysis retained censor intervals and reconstructed the zero-sum role cancellation of each single B32 selfmirror. Paired intervals and all reported family bootstrap quantiles were checked from raw games. Chess utility here uses actual cost to the frozen horizon; future costs after censoring remain unobserved.

The seven lanes each retain eight families. Hex evaluator twins share their family plans and are kept as separate conditional evaluator analyses. The observed means demonstrate game dependence:

| Lane | H50 minus D100 mean utility interval | H50 minus D50 mean utility interval |
|---|---:|---:|
| Chess | [0.368125, 0.743125] | [-0.111875, 0.138125] |
| Go 5 | [-0.244375, -0.244375] | [0.0175, 0.0175] |
| Go 9 | [-0.001875, -0.001875] | [0.0975, 0.0975] |
| Hex 5 rollout | [-0.169375, -0.169375] | [0.006875, 0.006875] |
| Hex 5 MoHex | [0, 0] | [0.005, 0.005] |
| Hex 7 rollout | [-0.343125, -0.343125] | [0.00875, 0.00875] |
| Hex 7 MoHex | [-0.10875, -0.10875] | [0.005, 0.005] |

These are observed family-mean censor bounds, not Bayesian credible intervals. The full bootstrap uncertainty is retained in `MULTIAUDIT101.json`. H50's same-state purchase equivalence to D100 does not imply whole-game performance or cost equality.

### Main games, inference units and signal size

The independent coordinate-line oracle and raw accounting reconstructed all 792 main games, 6,494 moves and 341,964 physical evaluator calls. Every planned family/checkpoint/arm/role key occurs exactly once. All primary per-family payoff, cost and utility means, and the 8,192 common-weight Bayesian-bootstrap summaries, were reproduced.

NN inference uses the 16 primary early/middle families; the eight deliberate proof families remain structural. Checkpoints and roles are within-family repetitions. The shard total `families=88` is 72 NN checkpoint/family occurrences plus 16 Rapfi families, not 88 independent statistical units.

The central incremental observations are narrow and concrete:

- PAID_PRIOR minus COMPACT_GEOM has mean score gain `0.0104166667` and utility gain `0.0209375`. One of the 16 primary families is positive and the other 15 are zero. The same win is shared by the three candidate heads.
- PC_ADD minus PAID_PRIOR has zero observed payoff/call contrast. PC_JOINT adds one physical call over its 96 primary games without an additional payoff gain.
- Rapfi H50 minus D50 has zero payoff contrast across all 16 families and mean utility gain `0.0070625`, corresponding to 113 fewer physical calls across the 32 candidate games. Seven family utility contrasts are positive and nine zero.
- H50 minus D100 has mean score gain `0.0625` and mean utility gain `0.2346875`; the latter's family-bootstrap 95% interval is `[0.0206439183,0.5281141444]`.

Empirical-support Bayesian probabilities of one do not supply unseen-family guarantees when only one or two nonzero family contrasts are present. The records correctly preserve this distinction and keep the original P2/A1 objectives open.

Across main and multi-game arenas, the locked total is 1,296 physical games, 16,767 moves and 658,826 game evaluator calls: 1,283 terminal outcomes and 13 chess censors. Preflight, root diagnostics, parity and timing calls are separate.

### CPU measurement and screening

The final timing raw stream contains exactly the preregistered 112 contexts, three heads, four modes and two repetitions: 2,688 queries and 2,568 evaluator calls. The checker reconstructed the seeded randomized execution order and verified each context/head's eight signatures across modes and repetitions. Every move, cap, visit, actual path and cache/call receipt agrees.

For the 76 historical active contexts, grouped into nine opening families, the family-mean CPU ratios are:

| Head | Native lazy / Python reference | 95% family-bootstrap interval | Native lazy / native full |
|---|---:|---:|---:|
| PAID_PRIOR | 0.667421 | [0.649819, 0.686644] | 0.992661 |
| PC_ADD | 0.656598 | [0.641171, 0.670820] | 1.001104 |
| PC_JOINT | 0.650869 | [0.635991, 0.665542] | 1.000964 |

Thus the combined native execution path reduces measured CPU by about 33–35% on this workload. The comparison includes the declared callback/serialization/model-initialization differences; it does not isolate projection arithmetic alone.

All three historical-active lazy/full intervals include one. Fresh-early PAID_PRIOR and PC_ADD show lower measured lazy CPU in their four-family subgroup—ratios 0.989287 and 0.957820, with intervals below one—while PC_JOINT's interval includes one. Screening effects are therefore workload/head dependent. Operation-count savings are established on the observed records; a consistent isolated CPU gain across heads/strata is not established. Mid/proof bypass timings are request-path measurements and do not measure active readout acceleration.

Arena CPU includes audit serialization and concurrent execution. It is not substituted for this serial compact-path comparison. Timing creates no payoff or strength evidence.

### MathHarness, source integrity and original purpose

The final update was independently recalculated from the C06 Git snapshot and locked family results. The four global operator mass changes follow the frozen `exp(clip((n/(n+8))*mean/0.10,-1,1))` contract. Every active-arm proposal and censor-aware multi-game signal matches its specified reference and inherited prior.

Exactly one fresh-main ID and one fresh-multi ID were added. The complete 13-token bank sums to 16,384; prior tables remain unchanged, inactive support remains present, and the inference coefficients retain their original identity. The timing ledger records zero independent strength observations.

The three original project-document blobs match actual `git show` bytes. The new NN first-four cluster keys are disjoint from the 213 recorded training families; first-four and full-board overlap checks against the 99 enumerated exclusion sources also pass. Direct replay of 188 historical multi-plan positions found no new canonical family overlap, including both prior Hex evaluator lanes.

The implementation remains a separate root metacontroller over fixed evaluators. Its new contributions are compiled readout execution, explicit purchase/readout separation and measured prospective comparisons. The documented zero-tunable aspiration, human cognitive validity, literal causal IIT/FEP interpretation, general performance guarantee and original P2/A1 targets remain their own open objectives. No new no-go result or automatic policy promotion is inferred from this cycle.

## CI and handoff boundary

Observed GitHub run `46549022940` at C06 source identity completed with:

- Release Rust job success: 2,840 passed, zero failed and 210 ignored, aggregated across 28 reported result sections. These are section totals, not a claim of unique tests.
- Real-loop smoke success: two passed.
- Python job failure at Ruff formatting, exit code 2. The log reports 1,645 files needing formatting, including 19 current Origin101 files and 1,626 earlier files, plus two earlier parser errors. The pytest step was not executed.

The raw Rust/smoke logs were independently hash-checked and the Rust section totals recounted. The final CI status and Ruff raw-log identity are retained in `CI_STATUS101.json` and the review execution manifest. This scope does not rewrite frozen research archives or bypass the CI gate.

C10 may preserve and publish the already authorized research result with these exact claim boundaries and the documented timing adapter. Further optional experiments or a repeated audit loop are not required to close this bounded review.

## Key evidence identities

| Artifact | SHA-256 |
|---|---|
| `RUN/review_code101/PRE_C08_CHECK101.json` | `9a137aac1bf2a518fab656c78241e8a6f3c3d7b9ba90dbef52100be65ea76b19` |
| `RUN/review_code101/PROVENANCE_CHECK101.json` | `d003ea1b908f7e643e161f2b3eb7897c93081113978cc8b66557defd15646b00` |
| `RUN/review_code101/CLOSURE_CHECK101.json` | `8823443045274a18e97e7f708fda063f41ecb6921e57b57f261b4bdda43dfc85` |
| `MAIN_ANALYSIS101.json` | `92781ca00bc71e476f2d985b68e663efc4182d2c8a8a52ba9b2ecb29d831f05d` |
| `MULTIAUDIT101.json` | `1490de60af4b7df0b4eb5db6a50cdcfd5b28d3825d9d038655bbfaa76bcd407b` |
| `TIMING101.json` | `03fc4b8ee29c1bcfae52e6b1290be2b1c0a1672cd0a3b7a1b5186f2783b99ae8` |
| `WEIGHT_UPDATE101.json` | `6fea28f5b8b70166aeaedd4792d5fcdba5244c372a80453fdd0c942bf8409271` |

Here `RUN` is `/home/cosmosapjw/quantum/research/quartz_origin101_native_run_20261201`; document-relative names refer to `docs/research/quartz_origin101_native_20261201`. Full source, input, binary and raw-stream hashes are in the linked manifests and review JSON records.
