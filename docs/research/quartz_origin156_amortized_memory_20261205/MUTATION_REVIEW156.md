# Origin156 mutation review and corrected source handoff

Date: 2026-12-05, Asia/Seoul. Review owner: `/root/literature156`; independent targeted reviewer: `/root/literature156/mutation_cost_review`.

## Decision and scope

**Code-review gate: pass for the corrected local source, with actual-results integration pending.** The original source had three concrete reporting/validation defects. Root explicitly authorized their local correction after the read-only review. The final source passes 23 local synthetic test methods. An independent reviewer found no blocker in the corrected core and checked the actual analyzer's pure pair-construction helper against production-shaped synthetic populations for both measurement windows. No actual Origin156 RESULTS analysis, search, fit, game, remote deployment, D/RUN write, NAS access or Git mutation was performed in this revision.

This gate does not establish a performance improvement, successful actual-data integration, or execution of the future proposals. Actual catalog recovery is supported by the preserved original-source readback, with its scope and identities below. The revised source has not received a new remote catalog run.

| Artifact | SHA-256 | Bytes |
|---|---|---:|
| Original `mutation156.py` | `d69ed4d18b2850408fb235693fcd52efcc5bcb0a47dc2ba65ce9669bb044313c` | 55,991 |
| Corrected `mutation156.py` | `e5724b0c8cba02204b215029e015807a4cff3aa3e70723929a476144b3c858e1` | 64,848 |
| Corrected `test_mutation156.py` | `81eddbbe0383da4d0ca3c48f497e52fb40928d29f6df61f2bbd22dff1512f22b` | 22,473 |
| Original input specification, unchanged | `74ef7cc80b76dfa498c62c6dc336861719bc71e36ab375bc5c5734196fe7b788` | 1,996 |
| Final test log `verification/TEST06.log` | `13ccf180049762683d23ea48501dd43edaf3a719802440e939d42d70577d39f0` | 3,457 |

Source location: `/workspace/scratch/65059a36fd14/origin156_build/mutation_agent/`. The original source, test, input, handoff, verification manifest and all six original verification files were copied byte-exactly into `history/pre_review_d69ed4d18b28/` before edits; `PRESERVATION156.json` records all 11 identities. Original paths inside the archived receipts remain historical provenance paths. They are not claims that those current paths still contain the old bytes.

## Findings, counterexamples and disposition

### F1 — Medium: incomplete or relabeled pair files could become complete observations

**Original source:** `cost_diagnostics`, originally lines 241–269, and the P01 criterion in `prospective_parameters`.

The raw-cell count was checked and each raw file was SHA-bound to RESULTS. However, adjacent COST/BINDING pair files had no expected cardinality, uniqueness, semantic label, source-direction or exact-set check. The analyzer writes those pair files separately; their own hashes are not pinned in RESULTS. With valid raw cells but two empty pair arrays, the original module returned `observed_complete_session_diagnostics`, zero paired contrasts and an empty positive-length list. P01 then treated the empty list as observed absence of savings and received `prioritize_mechanism_test`. A repeated pair was likewise accepted, and comparison labels were not checked against actual raw arm or binding-scope labels.

**Correction — implementation-verified:** reconstruct the complete frozen comparison set from the hash-bound raw groups. Require all five main labels or all four binding labels per group; production additionally requires 23 declared lanes spanning six families, the six frozen main contexts, binding lengths 1/2/8/32, both resources and each declared window. Exact measurement/semantic IDs, source direction, comparison, file kind, coordinates, binding scopes, raw SHA/path linkage and unique pair identities must agree. The expected comparison total must match RESULTS. A single production window has 2,116 cells and 2,576 pairs: 1,656 main plus 920 binding. Two windows have 4,232 cells and 5,152 pairs. Omissions and substitutions fail before diagnostic output is produced.

The output now explicitly distinguishes the new pair-file hash from an upstream hash commitment. Its scope is content reconciliation against the RESULTS-bound raw population, rather than an invented claim that RESULTS committed the entire pair-file bytes. Tests falsify empty/missing files, same-cardinality duplicates, semantic label/source-direction substitutions, wrong file placement, raw-label substitution and inconsistent RESULTS totals.

### F2 — Medium: positive binding horizons included failed fixed-logical parity

**Original source:** the binding-horizon append and aggregate in `cost_diagnostics`, originally lines 257–269.

The original module preserved parity violation lists in grouped diagnostics, but still included those same pairs when deciding which binding lengths had positive savings. An independently reproduced six-family example with every parity flag false yielded a positive length `[1]` from a 20 ns family-macro CPU saving. The measured CPU difference was real within the synthetic inputs; its label incorrectly suggested a controlled amortization observation despite the violated policy/model/work condition.

**Correction — implementation-verified:** retain every unconditional CPU observation and all its IDs, then separately require complete declared lane/window/family coverage and passing parity for conditional eligibility. A single violating pair invalidates the conditional estimate at that length. Failed observations are not removed, and weights are not renormalized. `conditional_whole_cpu_saving_ns` is null when ineligible. `observed_positive_saving_lengths` is null when there is no eligible observation; an eligible population with no positive saving yields an empty list. P01 remains pending unless every declared horizon length is eligible. The proposal's evidence status follows its available mechanism criterion.

Tests cover all-parity-pass, all-parity-fail, one-lane failure and a missing family. The unconditional synthetic CPU macro remains 20 ns in the parity cases, while the conditional label changes. This is a validation witness, not measured Quartz performance.

**Explicit remaining dependency:** parity is an analyzer claim. The mutation module checks Boolean claim shape, its own fixed-logical conjunction, consistency with recomputed logical totals, and the exact RESULTS parity count/violation-ID set. It does not independently recompute every query's policy/chosen/value/model equality. That work remains in the frozen analyzer. This limitation is now stated in JSON and the human report; no second search replay or redundant science analysis is claimed.

### F3 — Medium: nominal real-margin counting contradicted floating route flips

**Original source:** `pair_sensitivity`, originally lines 186–198, and gate statistics.

The original bound checks allowed a numerical tolerance, but `strict_stability_condition` used only `abs(fx) > hidden`. A finite-precision cancellation witness used one hidden row with coefficients `(0.1, 0.2, -0.3)`, inputs `(1,1,1)` and their next representable values, and a bias at the midpoint. It produced scores approximately `-1.3877787807814457e-17` and `+1.3877787807814457e-17`, a hidden bound `6.162975822039155e-33`, and tolerance `2e-10`. The actual route flipped while the old strict-stability field was true.

**Correction — numerically checked and implementation-verified:** retain `nominal_real_margin_condition` separately, require `abs(fx) > hidden + tolerance` for the strict floating diagnostic, and expose `floating_boundary_unresolved`. The same witness now has route flip true, unresolved boundary true, strict stability false. The real-arithmetic inequality remains a mathematical statement under its assumptions. The implementation still explicitly reports `directed_rounding_enclosure: false`; this correction does not turn the ad hoc tolerance into a certified error bound.

## Actual recovered catalog: evidence and limits

The preserved `REMOTE_CATALOG_TOOL01.json` stdout was parsed and compared with `CATALOG_CHECK01_TRANSCRIPTION.json` and the original verification receipt: the objects agree exactly. The tool records process 1426579 as finished and `isError: false`; it does not expose a numeric shell exit code, so this review does not invent one. Its status is `catalog_only_readback_verified` and source SHA is the original `d69ed4…4313c`.

| Observed quantity | Count |
|---|---:|
| Historical contexts | 1,051 |
| Final155 contexts | 20 |
| Recovered contexts | 1,071 |
| Current156 stages in that snapshot | 15 of 20 |
| Retained payload objects | 791 |
| Historical numeric-literal-only contexts | 779 |
| Historical unresolved contexts | 20 |
| Historical contexts with substantive resolved references | 212 |
| Historical embedded-final-record-only contexts | 40 |
| Unique numeric / structured / text / exact-AST objects | 593 / 139 / 35 / 24 |

The four contextual resolution counts sum to 1,051; the four object-kind counts sum to 791. Context counts and unique objects are different quantities. Neither is an independent-trial count or a count of complete runnable historical algorithms. Missing C06–C10 in that earlier snapshot are explicitly preserved; final closure requires `--require-current-complete`. No original failed/unknown state becomes a success. All whole-candidate-rerun flags and new-performance-credit flags remain false.

Observed original input identities in that receipt were:

| Source | SHA-256 |
|---|---|
| Current harness snapshot | `6b956dd45923f5a1393121cf3b9e10788aebff45bea4700dd9549433b317bb19` |
| Parent harness | `d193d38583cb383dd9c4779d2c928a29f9e86e51d07dcfd13ebad71d79378938` |
| Parent mutation | `333c32f203c8a10e36a1e3994e6e88cc27531d8b3c2d789f33ab0d49f1fc980b` |
| Payload library | `693a91eb8609d0525a7dccfabcd955accca72915a7ff9de98a6bb6bb2c36d202` |
| Recovery | `1cd85bba5a6f9472aa29b1d48ea864816f19e7a380d60e781a824c87fdd409eb` |
| Registry | `4e5b0b20bb3a0a2072feb257650eedce938ac287d9e46b640b9ed271b191abba` |

This review rehashed the local preserved evidence and checked the transcription. It did not remotely rehash those large source files. The revised `build_catalog` function source remains byte-equal to its original definition (function-source SHA `22ad3410d28ea2886cc2aa2a5adc00c92100240f2594f3db46b42e9f9750f495`). This supports unchanged catalog logic, without relabeling the original actual run as a run of the revised full module.

## Scientific honesty checks retained

- Whole CPU is recomputed from each raw receipt as native lifetime CPU plus client CPU once. Physical and logical counts are recomputed from query sums; nested timers are not added. Tradeoff classifications and cost ratios come from these raw values rather than copied derived scores.
- No heldout loss, heldout proxy or game outcome selects a current model, threshold, trace decay or optimizer. The poisoned-heldout regression remains passing. The eight future grids are disclosed recipes with `executed: false`, no current model/contract mutation and no new performance credit. With 23 lanes, the 3,220 generated argument objects are future arguments, not 3,220 executed experiments.
- P/Q local geometry still uses each arm's own current post-base comparator, retains actual acceptance/fallback status, and joins fit/ledger sources to the upstream archive reconciliation. The original archive is not falsely claimed to have been rehashed again here. `head_diagnostics` source is unchanged, SHA `fd64f20eb36b911cb52e8c41800beec7707f3ae97c5b8a0c1d52e57a644951d5`.
- Gate F/M feature comparison remains an offline application of frozen G/T/B, not a live T/G counterfactual. Fixed logical inputs do not equate timing-dependent controller history or physical computation.
- The binding state and trace are not relabeled as complete CTM/CMM/plastic CTM/SNN models. Failed historical architectures remain typed component proposals. `expand_executable_probes` source is unchanged, SHA `32f9446459775a9b9f9528fa89e623e870e05754cc72b278931a64d39f140dec`.

## Verification and next owner

Final command, actually executed on the final source:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s origin156_build/mutation_agent -p test_mutation156.py -v
```

`verification/TEST06_RESULT.json` records exit code 0, 23 methods, reported test time 0.177 s, and source/test/log identities. The original 17-method result remains unchanged in the history directory. Tests use temporary synthetic files and the existing local synthetic P/Q arrays; they do not invoke native search, Torch training, external engines or a science driver.

The independent reviewer checked corrected core SHA `77fadfca2ebab099f04589a6163da83a800146c6f9674177876bc0c893f7991c`. Its additional in-memory check used 23 synthetic lane names spanning six families, actual `analyze156.cost_pair`, and the frozen context specification: both 2,576-pair and 5,152-pair populations were accepted with lengths 1/2/8/32 eligible. This is schema/population compatibility, not validation of actual receipt files. The final `e5724…58e1` revision changes only two human-report lines after that core review, to expose the same eligibility/provenance limits; final TEST06 covers the final source. A reviewer-only script typo initially raised `SyntaxError` before execution, then the corrected in-memory check completed; production code was unaffected.

**Next owner: root.** Reupload the corrected module and review evidence before actual mutation analysis. After the frozen RESULTS and adjacent pair files exist, run the requested actual-source analysis. A validation failure must remain a failure and be diagnosed without weakening the frozen experiment or inventing missing records. Refresh the current-stage catalog at final C10 through the existing stage/checkpoint sequence. Backup, publication and final external restore remain root's operational responsibilities. No code-level review blocker remains; actual-results integration and final-stage completeness remain unverified until those actions produce their own receipts.
