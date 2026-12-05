# Independent C09 review of actual Origin155 outputs

## Disposition

**The final raw receipts, derived aggregates, and actual empirical harness updates reconcile.** One bounded read-only pass independently recomputed the cost and learning aggregates, all 506 game completion bounds and alias eligibility, and all 17 credit events with 5290 context-qualified components. No discrepancy was found within this scope.

The scientific outcomes are mixed. M has lower pooled geometric CPU ratios in both resource modes; G's fixed-logical difference is small and changes sign between windows, while its CPU-mode cost is higher. Repository CI remains separately unresolved. A successful receipt reconciliation does not mean the study shows uniform improvement or that complete CI is green.

## Execution and identity

The checker ran once on the authorized device through Python stdin, from **2026-12-05T01:37:47.124781+00:00** to **2026-12-05T01:38:13.615259+00:00**, returning exit code **0**. Its measured runtime was **26.491 seconds**. It read and hashed **4764 files, 3,027,576,871 bytes**, and verified that their filesystem identities were unchanged at the end.

The checker imports only the Python standard library. It imports no study module, invokes no fit/model/native/game/credit operation, and writes no remote file. Four tiny local arithmetic cases checked the independent equal-family calculation, unknown/empty completion bounds, sequential priority clipping, and proposal floor before the actual pass.

| Artifact | Bound SHA256 |
|---|---|
| Reviewer checker | `44606e6bf39875c76a32a7155ecd1a7c2ea13c48e2b86e083c068898f9e672c2` |
| PLAN155 | `313c7eff0e29ed0f8632cfbcfa1bb9d0a2e8726364944fb4367a95e6e749825f` |
| RESULTS155 | `8d5bdd229507c751a0b8651dfa2f21eca25eb866ebb130687659ed6bbdb85041` |
| COST_PAIRS155_ALL | `2b92b83d1fc4223677f480f00c6344d55b9ab74635f62e0adc689fe3402b20a1` |
| LEARNING_PAIRS155_ALL | `454d6ee388c09917110448530e2ddfe960f818cdfe694d82b5ecb5a829d39ce1` |
| CREDIT_PLAN155 | `43d4d407a6a5b2158ec49f4ede933c41a15e2fab3b526542ff69c487ee0cffae` |
| CREDIT_RECEIPT155 | `0e71c8ba54eaf1582ae5e7d48c58abdd219a10f1ed176aa311e9403b0bf1c08e` |
| C08 harness before credits | `cec959cff77550c4fa762e65f777cc7b820481313e379b72af7f03fb594e0596` |
| C08 harness after credits / live harness | `3281f4f2b27370432970e77ca1b5e3765737ef8d7c01f995334e9bcaab1fe35b` |

RESULTS, the credit plan, and the live harness were additionally pinned to the exact ready-state hashes supplied by the root before execution. The report includes the actual source-file identities, which match the previously reviewed analyzer, credit builder, reconciler, fit driver, research API, harness, and frozen specification. The read-only pass did not perform a Git, CAS, or restore verification while C08 checkpointing was in progress.

The full structured result is in `C09_REVIEW155.json`; the complete captured process output is in `C09_EXECUTION155.log`; the repeatable procedure is `c09_reconcile155.py`. Comparison tolerances were relative `1e-12` and absolute `1e-14` for floating arithmetic. Integer counts, identity maps, expected populations, routes, and context/component keys were exact.

## Cost results

All **3680 cells**, **4416 paired contrasts**, and both frozen windows were present. Every raw cell had the expected context/arm/PLAN/binary identity, completed exit status, positive CPU cost, and the identity

\[
T_{\mathrm{all\,in}}=T_{\mathrm{native\,wait4}}+T_{\mathrm{client}}.
\]

The checker independently recomputed ratios from those raw integer CPU times. It verified every pair row, within-lane means, equal-family means, pooled geometric ratios, both windows, per-family ratios, per-context summaries, and additive per-query differences. Nested timing diagnostics were not added to the primary total.

Fixed-logical policy, selected move, and root value agreed across all five arms in every cell group. This accounts for the **2208** fixed-logical paired contrasts in RESULTS.

These are candidate/baseline geometric CPU ratios after the frozen equal-lane-within-family and equal-six-family aggregation. Values below one mean lower measured cost.

| Comparison | Fixed-logical CPU ratio | CPU-mode CPU ratio |
|---|---:|---:|
| M/F | 0.972165597 | 0.987540263 |
| G/F | 0.999233488 | 1.009651288 |
| C/F | 0.992606076 | 1.010779475 |
| Z/F | 1.008765938 | 1.021230339 |
| G/M | 1.027842880 | 1.022389998 |
| G/C | 1.006676780 | 0.998883844 |

M/F corresponds to approximately **2.78344% lower** pooled fixed-logical cost and **1.24597% lower** pooled CPU-mode cost. This is a finite descriptive ratio, not a uniform guarantee over families or future runs.

G/F fixed-logical ratios were **0.994325101** in window 0 and **1.004166104** in window 1, pooling to **0.999233488**. The sign changes between windows. Its CPU-mode pooled ratio was **1.009651288**, with both window ratios above one. C/F's pooled fixed-logical ratio was **0.992606076**, while its CPU-mode ratio was **1.010779475**. The paid null Z/F was above one in both pooled resource modes.

The per-cell measurements include native/client process startup, warmups, and close costs according to the frozen protocol. Acquisition, student training, and development/setup amortization are separate quantities. This review did not independently recompute the closing amortization diagnostics.

## Heldout learning results

The checker read all **230 completed fit receipts**, their actual final model bytes, the common lane/seed initial models, and teacher identities. It independently formed all **230 learning pair rows** across five comparisons and checked their exact raw-fit digests, aliases, heldout differences, and lane/family aggregates. The recorded **11,040 optimizer updates** and per-arm training CPU subtotals agreed with the fit receipts.

Positive improvement means lower candidate heldout loss, hinge, or proxy regret, respectively. The base metric is the common-reference CE+MSE used by the prospective learning-credit rule. The hinge and worst-member proxy-regret columns are diagnostics, without additional learning credits.

| Comparison | Base CE+MSE improvement | Hinge improvement | Proxy-regret improvement |
|---|---:|---:|---:|
| M/F | 0.012269916 | 0.147096687 | -0.000530483 |
| G/F | 0.013446792 | 0.063029848 | -0.000089100 |
| D/G | -0.014001754 | 0.686076304 | 0.019226206 |
| P/G | 0.002742140 | 0.036203258 | -0.000128229 |
| P/D | 0.016743894 | -0.649873046 | -0.019354435 |

All five learning comparisons had **zero byte-identical aliases**. G/F and P/G have positive macro base-loss improvements, while their proxy-regret differences are slightly negative. D/G reduces the hinge and proxy regret while worsening base CE+MSE. P/D lowers base loss relative to D but has a larger hinge and proxy regret. These are distinct observables and do not establish a common ordering of the methods.

The source-bound analyzer reports **2080 accepted P corrections out of 2208 attempts**, with **128 observed-base-increase rejections** and zero reported accepted-step local nonincrease violations. The C09 pass cross-linked all **230 A1 reconciliation records** and the recorded fit counters, but did **not** independently reread gradient NPZ payloads or repeat SGD. The local P comparator remains the same training batch at the current post-base checkpoint; the positive macro P/G heldout difference is empirical, not a consequence of that local theorem. For example, the Go-family P/G base improvement is negative.

## Native game results and censoring

All **506** planned game IDs/specifications and opening identities were present. The checker bound candidate/baseline model identities, derived alias eligibility from their actual bytes, and verified that each known result agreed with a completed successful native terminal state. Unknown outcomes were retained.

The total population contains **205 wins, 10 draws, 191 losses, and 100 unknowns** from each declared candidate's perspective. Statuses are **406 completed, 99 censored, and one void**. There were zero alias null controls, so all 506 games remained strength-eligible. All recorded overlap flags were false; the pass aggregated those flags and did not repeat full state-key overlap reconstruction.

| Kind / comparison | N | W / D / L / U | Equal-family completion interval |
|---|---:|---|---|
| search M/F | 46 | 19 / 0 / 22 / 5 | [0.012500000, 0.162500000] |
| search G/F | 46 | 23 / 0 / 19 / 4 | [0.154166667, 0.354166667] |
| search C/F | 46 | 22 / 0 / 19 / 5 | [-0.375000000, -0.225000000] |
| weight M/F | 92 | 45 / 1 / 25 / 21 | [0.175000000, 0.383333333] |
| weight G/F | 92 | 35 / 2 / 35 / 20 | [-0.081250000, 0.152083333] |
| weight D/G | 92 | 33 / 3 / 34 / 22 | [-0.200000000, 0.050000000] |
| weight P/D | 92 | 28 / 4 / 37 / 23 | [-0.077083333, 0.214583333] |

The displayed intervals are the **frozen equal-family completion bounds**, not confidence intervals. Unknown games can contribute any score in `[-1,1]`; they were not converted to draws.

Equal-family weighting matters materially. Search C/F has a pooled raw completion interval **[-0.043478261, 0.173913043]**, yet its frozen macro interval is **[-0.375, -0.225]** because the family weights differ from game-count weights. Search M/F has a pooled raw interval **[-0.173913043, 0.043478261]** and a positive macro interval **[0.0125, 0.1625]**. Both calculations reconcile; the difference is the prospective estimand, not a censor or denominator error.

Under the frozen conservative strength-score rule, search M/F and G/F receive positive increments, search C/F receives a negative increment, and weight M/F receives a positive increment. The G/F, D/G, and P/D weight intervals include zero and therefore receive zero strength increment. These finite outcomes do not support an Elo or independent-sample significance claim.

## Actual harness updates

The reviewer independently rebuilt all proposals from the raw receipts and verified exact prospective mapping, artifact hashes, score-source hashes, semantic contexts, raw-ID maps, event IDs, and component keys. Replaying the recorded empirical sequence reproduced every before/after log priority and final normalized weight, including the `[-1,1]` score rule, `[-4,4]` priority rule, and 20% uniform proposal floor. No score or priority clipping was activated by these particular 17 increments.

| Class | Contexts | Context-qualified components |
|---|---:|---:|
| Cost | 6 | 4416 |
| Learning | 4 | 368 |
| Search strength | 3 | 138 |
| Weight strength | 4 | 368 |
| **Total** | **17** | **5290** |

Each context was unique, no semantic component was repeated within a context, and every component pointed to its expected empirical event. Stage evidence and candidate metadata were preserved. The live harness was byte-identical to the after-credit snapshot.

| Candidate | Events | Empirical increment | Final log priority | C08 proposal weight |
|---|---:|---:|---:|---:|
| N155-C01 | 5 | 0.258584454 | 0.259277181 | 6.77701% |
| N155-C02 | 5 | 0.154862624 | 0.160703569 | 6.24515% |
| N155-C03 | 3 | -0.229761465 | -0.223920520 | 4.60588% |
| N155-C07 | 2 | -0.014001754 | -0.021664292 | 5.38928% |
| N155-R07 | 2 | 0.002742140 | 0.002742140 | 5.49498% |

Only the prospectively selected composite routes received these increments. Z/F, G/M, G/C, P/D learning, hinge/proxy diagnostics, and external absolute outcomes did not create extra empirical credits. The component total is provenance accounting, not an independent sample count. These priorities are exploratory allocation weights, not posterior probabilities or isolated causal effects of each named component.

## Separate unresolved CI status

The root reported GitHub run **47461196009** for published C07 head `d03f0fdfa69b23925609165d5faf2464585b4d75` as **tests-gate failed**. This reviewer did not independently fetch or rerun that CI execution.

The supplied status is Rust **867 passed / 1 failed / 89 ignored**, with `test_phase8c_run_par_quartz_honors_search_policy_halt` reporting **974 iterations against an 800 threshold**; Python Ruff reported **723 files would reformat**, and pytest was skipped. The real-loop smoke succeeded. The root reported the failed Rust test's blob as unchanged from BASE, but that does not establish a benign cause.

CI remains **unresolved**. This report makes no complete-CI-green claim, and final-head CI requires its own readback.

## Review boundary

No discrepancy was found in the actual-output or empirical-allocation checks performed here. No science file, RUN data, fit, model, gradient archive, native game, or harness event was changed by the reviewer.

This review does not repeat original gradient-array verification, model inference, game execution, exclusive-machine/load validation, external-engine validation, or the C08 backup/restore proof. It does not independently remeasure heldout losses or reconstruct every overlap key. Its verified conclusion is that the exact supplied raw receipts, the frozen estimands, the published aggregate results, and the actual empirical harness updates agree within the stated numerical tolerance.
