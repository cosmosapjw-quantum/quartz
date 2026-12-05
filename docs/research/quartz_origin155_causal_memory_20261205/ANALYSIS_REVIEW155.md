# Static review of Origin155 analysis and empirical allocation

## Disposition and scope

**Two substantive evidence-reconciliation gaps remain open in the reviewed source versions.** The main cost/learning estimands, censor convention, route mapping, and planned17/5290 arithmetic are consistent with the frozen specification. No experiment or existing fit was run for this review. The current findings concern whether later C09 claims and empirical allocation are independently justified by their input artifacts; they do not assert that an unproduced scientific result is wrong.

The root has accepted the findings and assigned the fixes: a dedicated fit reconciler will validate gradient streams and provenance, while the credit builder will independently recompute and bind score inputs. This report is the **pre-fix static record**. A later narrow review must bind the resulting source versions, and actual scientific outputs must still be checked at C09.

## Source identity

Local source hashes matched a read-only remote snapshot at **2026-12-05T00:48:59.841259Z**. Scientific modules were not imported or executed by that identity check.

| Source | Reviewed SHA256 |
|---|---|
| `analyze155.py` | `161633da4646f0d3fb0f982b900fa3907e4e3e915d3e6cc7d982a944378ffbfc` |
| `credit155.py` | `1608152905501d5fc581eadaa2cd4d46d157125601bb9b7670830d2f211a69ed` |
| `harness155.py` | `6ebb2da965f05222013d89a061e777a859ecc2ad9bac402dcc40a764881493cc` |
| `research155.py` | `7a84536aa4adee707717427c73962c0564d990493256343abfe162644251c165` |
| `fit155.py` | `ddfc65a11aae1e253113b1ebe353dcb4812ebba9d70737cf5ade0dd2246739de` |
| `NUMERICS155.md` | `62c99b6342651aad637024d30657e69fb8a3a15ced42d48f26f63518ae0f5fd1` |
| `EXECUTION_CONTRACT155.json` | `01db18c4378b26c77e9f37412def3c3b1351aff50aceeba97f9b2ec28c63cdfe` |
| `INPUT_AMENDMENT155.json` | `c0e1e700270b2a09068e8ec0b60f2324a995204b7a867dce7d4c8ebc63e759ea` |

The inherited model/protocol helper reviewed for the output schemas has SHA256 `44d01d3ba8fe6c71240c8c6f033cf2bacdc50b1c11a306ab59665fe375e12c47`. The remote identity evidence is retained in the companion JSON.

## A1 — P gradient/ledger/input reconciliation is incomplete

**Status: open; close before claiming complete original-gradient verification at C09.** The current analyzer checks each NPZ's external SHA, calls `verify_archive`, requires the primary steps1–48, and compares initial/final model hashes. `verify_archive` proves consistency of the arrays with their embedded hashes, shapes, and declared stream lengths. It does not prove that the declared P base/hinge/direction streams match the actual call counts or acceptance history.

The analyzer currently sums `extra_head_gradient_calls` from fit receipts and collects P acceptance rows without cross-checking those counts against the archived extra streams. It also does not bind archive mode, completion/provenance, source identities, and stored input tensor identities to the requested lane/seed/label, frozen PLAN, actual teachers, and training roots. An internally self-consistent archive with the wrong mode/input metadata or incomplete extra streams can therefore pass the present archive checks. This is an integrity gap in the verification claim, not evidence that the current fit writer produces such an archive.

Minimum closure conditions:

- Verify archive schema/status/mode/original-execution provenance and source hashes against the wrapper fit and frozen PLAN; bind initial/final model bytes and the common lane/seed initial model.
- Reconstruct the declared stored training tensors from the SHA-bound teacher file and training roots, including G-teacher selection for D/P, exact legal and independent best masks, gaps, values, and proxy identity. Compare their shape/dtype/raw-byte identities with the archive input manifest. No fitting is required.
- Require unique, ordered primary steps1–48 and exactly six primary float32 parameter arrays per step. Reconcile their counts with primary backward calls and successful SGD updates.
- Reconcile the P base/hinge/direction stream step sets with the actual ledger stages and extra-call counts. **Do not require48 directions blindly.** A zero-base-gradient rejection still captures base and hinge gradients but no direction. A nonfinite baseline rejection can stop before both extra gradient calls. A rejected nonfinite direction can remain in the original archive because it was actually computed and captured.
- For accepted rows verify the computed analytic conditions, recorded step cap, finite actual losses, local base/hinge nonincrease, value equality, serialization/non-policy invariants, and baseline/candidate finite-mask flags. For rejected rows verify exact fallback. Reconcile accepted/effective/byte-change counters with the ledger.

The existing P output correctly limits its safety claim to the same training batch and current post-base `theta_B`. The new reconciler must retain that limit; no final P-versus-G or held-out ordering follows.

## A2 — Allocated scores are not independently reconciled with their bound artifacts

**Status: open; close before applying empirical credits.** Cost and learning proposals obtain their scalar scores from `RESULTS155.json`, but their harness evidence artifacts are the cost/learning pair files. The current credit builder verifies raw file hashes and pair counts, but does not recompute cost ratios, learning differences, or aggregate scalars from those validated raw files, does not assert the pair aggregate equals RESULTS, and does not bind the score-producing RESULTS/analyzer identity into those proposals.

Consequently, changing a derived RESULTS scalar while retaining valid raw hashes and pair files can change the credited score without failing the current checks. This is a direct source-level counterexample to independent score reconciliation. No result file was changed or fabricated during this review.

Minimum closure conditions:

- Bind the exact current analyzer source and RESULTS artifact identity used for allocation.
- Recompute cell CPU ratios/log ratios and learning deltas from the SHA-validated raw records, then independently apply the frozen lane/family aggregation to those pair rows. Assert agreement with RESULTS, including both cost-window summaries.
- Recompute native game summaries from the exact planned raw game set, including alias eligibility and unknown outcomes, and assert agreement with the strength aggregates used for scores.
- Check uniqueness and exact planned row/key sets, not just list lengths. Require the expected raw component counts by context,17 empirical events, and5290 context-qualified component keys after application.
- Retain clipping, prospective route mapping, diagnostics exclusions, and the same-context duplicate-credit gate unchanged.

The root has explicitly proposed these fixes without changing scientific scoring formulas. This review does not authorize a new outcome-dependent score or population rule.

## Findings closed by static inspection

### Cost denominators, aggregation, and CPU accounting

For each resource/comparison, the analyzer averages log2 CPU ratios within lanes and then averages lane means within each of the six families, followed by an equal-family mean. Both windows are retained separately and pooled descriptively. This matches NUMERICS. Incomplete or failed cost cells cause an assertion rather than selective dropping.

The primary cell CPU identity is native process `wait4` user+system CPU plus the declared enclosing client process CPU interval. The inherited `Native.close` uses per-child `wait4`, so this is not a thread-global child-CPU delta. Header, inference, artifact load, stop-tail, and memory counters are diagnostics; the analyzer does not add them to the primary total. No nested-timer double count was found in these modules.

`training_cpu_ns_by_arm` sums fit-function CPU intervals, including their capture/archive work. It is not the all-in lane/campaign CPU: held-out measurements, native parity/epoch checks, and enclosing phase overhead have separate receipts. Adding those enclosing totals to their nested fit intervals would double-count; the reviewed analyzer does not do so.

The physical/logical work ratios use `max(1, baseline)` denominators. The current cost protocol always includes an initial nonterminal query in every cell, so an all-zero baseline cell is not an intended case. If a future population allows zero-work cells, these ratios would need explicit undefined/zero-denominator treatment rather than being interpreted as percentage savings.

### Censoring, aliases, and strength intervals

The producer records nonterminal caps/timeouts as unknown outcomes, native Japanese cycle-void cases as unknown, and invalidates a terminal score if the native process exits unsuccessfully. The analyzer counts those records in U and computes `(W-L-U)/N` and `(W-L+U)/N`. It does not convert censored games to draws or report Elo/confidence intervals.

Byte-identical weight-model pairs are excluded from the strength-eligible denominator; their raw games remain in the planned diagnostic total and raw provenance. Search-arm comparisons remain eligible despite sharing evaluator bytes, which is correct because their search policies differ. The producer derives alias eligibility from actual model identities before play.

The existing `bounds([])=[-1,1]` is a conservative no-eligible-family convention; it is not an empirical observation or the fraction formula at N=0. N=0 remains visible in the output. No rule change was requested here; an empty eligible family must continue to be described as uninformative rather than as a measured score or draw.

### Learning and local P scope

Learning deltas use the common-reference test-set base CE+MSE, with positive values meaning lower candidate loss. Hinge and proxy regret changes are diagnostics, not extra credits. The pair artifact retains lane, seed, comparison, alias status, reference coverage, alias floor, and raw fit identities. Macro learning aggregation averages both seeds within each lane before equal-family aggregation. Seed-specific rows remain available and must not be described as independent families.

The original fit implementation compares each candidate only with its own current post-base P checkpoint. The analyzer's `P_local_guard` wording preserves that scope. A1 concerns the completeness of its artifact verification, not an algebraic defect in that local rule.

### Planned counts and repeated evidence

The final two-window cost population has3680 cells. Each resource/comparison credit uses368 pairs and736 raw candidate/baseline cell identities. Four credited learning comparisons each use46 pairs and92 fit-record identities. The seven strength contexts contain138 search games and368 weight games in total.

| Credit class | Contexts | Components per context | Total context-qualified components |
|---|---:|---:|---:|
| Cost | 6 | 736 | 4416 |
| Learning | 4 | 92 | 368 |
| Strength | 7 | 46 for each search context;92 for each weight context | 506 |
| **Total** | **17** | — | **5290** |

This is a provenance count, not an independent sample count. Repeated F/G baselines across different contrast contexts are expected. Within an exact context, the harness locks each semantic raw ID against repeated credit; the stored digest binds its bytes. A changed file digest does not authorize reusing the same semantic ID in that context.

The prospective mapping matches NUMERICS: M/F→C01, G/F→C02, C/F→C03, D/G→C07, and P/G learning plus P/D strength→R07. P/D learning, G/M and G/C cost, Z/F, absolute external results, and hinge/proxy changes receive no additional increments. The score clipping and20% uniform proposal floor remain exploratory allocation rules, not posterior probabilities.

## Evidence boundary and next review

No scientific result, fit, game, analysis result, or credit event was executed or mutated by this reviewer. The remote call read source bytes only. The present disposition is **static formulas/counts reviewed; A1/A2 awaiting implementation closure; actual C09 results not yet available for verification**.

After the root-owned changes, rebind only the changed analyzer/reconciler/credit paths and their evidence interfaces. At C09, separately reconcile actual complete artifact populations and preserve failures/censors. This document must not be treated as a pass for unproduced data.
