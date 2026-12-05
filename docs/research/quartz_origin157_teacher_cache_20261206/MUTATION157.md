# Origin157: source-preserving mutation and MathHarness update

Date: 2026-12-06, Asia/Seoul. Producer: `harness157.py`.

This document fixes the computation before the final campaign aggregates are consumed. The implementation writes `MUTATIONS157.json`, `MATHHARNESS157.json`, `HARNESS_UPDATE157.json`, stage-specific immutable receipts, and raw diagnostic receipts only after the primary fit/binding cost windows close. `update --stage C08` requires exactly the first 18 chronologically registered candidates; C09 permits 19 and C10 requires all 20. Code presence does not establish that these computations have run; the source-bound receipts do.

## Historical objects, contexts, and actual execution

The retained `RESURRECTION156.json` has 1,071 contexts and refers to 791 retained payload objects. The final 20 candidates in `MATHHARNESS156.json` add 20 distinct historical contexts, yielding **1,091 contexts**. This update does not relabel the previous file as already containing 1,091. The 791 payload values are copied exactly from `RESURRECTION153.json`, whose full-file SHA is checked against the preserved Origin155 closure. Origin156 records, status/failure fields, source pointers, and final candidate records are retained as nested originals.

Each historical context receives one explicit component mutation operator. Inherited route metadata selects typed identity/transport guards, post-base PC caching, causal lifetime gates, teacher-to-student transfer, exact mean-subtracted variance allocation, a gradient-matching coreset, or a bounded equation-to-shadow adapter. A record states the executable operation, applicability conditions, next validation obligation, and current or future consumer. Unclassified source is explicitly marked as requiring an equation/variable mapping; it is not silently treated as a compatible algorithm.

The distinction is strict:

- `registry_generated_component_proposal` means that a guarded research proposal was constructed from a preserved context.
- `individual_mutation_executed=false` and `whole_candidate_rerun=false` remain attached to all 1,091 historical entries. Merely routing an old idea to a consumer does not establish that it was implemented or successful.
- Executed current consumers are listed separately with their actual raw-component event IDs. Their measured outcome can update the directly corresponding N157 candidate; it cannot improve all of that candidate's ancestors or all entries routed to the same mechanism.

This recovers useful components from unsuccessful candidates while preserving the failed whole-algorithm evidence. A historical board-only cache, for example, can contribute a binding or storage idea only after rule/history/model identity becomes a verified precondition; its original correctness failure is retained.

## Priors and empirical weights

The inherited exploratory transfer rule is

\[
\ell^{(0)}_j = 0.25\,\operatorname{mean}_{k\in\mathrm{lineage}(j)}\ell^{156}_k.
\]

R01–R06 were initially stored with `log_priority=0` and no `initial_log_priority`, although the intended rule was already the one above. The update records each original value, parent lineage, parent values and corrected initial value in `prior_repairs157`. This is an initialization repair, with **zero empirical evidence**. Existing nonzero or already-updated values that disagree with the contract cause an error rather than a silent rewrite.

The global legacy `log_priority`/`proposal_weight` fields retain lineage-only exploration metadata so that incompatible measurements are never implicitly averaged. Actual outcome updates live in separate **cost, learning, and strength namespaces**, and within those namespaces in separate measurement units. In particular, relative full-network loss reduction and frozen-head CE differences in nats are not numerically pooled.

Within each unit, each event is first aggregated with equal weight over the six game families. Every family must be represented; many Go rule lanes do not give Go a larger macro weight. Cost and learning use the finite observed family mean, clipped to `[-0.25,0.25]` as a bounded scheduling heuristic. For strength, a finite completion interval containing zero contributes exactly zero. If it excludes zero, the endpoint nearest zero supplies the signed bounded score. These completion intervals are not confidence intervals.

Multiple contexts attached to one candidate/namespace/unit are combined by a fixed equal-context mean. They are not added as independent likelihood increments. The proposal distribution is

\[
q_j=\frac{0.2}{K}+0.8\frac{\exp(\ell_j-\max_k\ell_k)}
 {\sum_k\exp(\ell_k-\max_m\ell_m)}.
\]

The clipping, transfer coefficient and 20% exploration floor are scheduler choices, not a derived Bayesian posterior or a probability of strength improvement. Raw family gains, bounds, units and context-specific results remain in the event ledger for alternative analyses.

Direct current mappings are: PC/P fit cost→R01; Q/PC fit/learning and Q/P native strength→R04; selected causal binding cost→R06; primary and frozen-head M/F learning plus native M/F strength→R03; actual sampled-head cost-variance consumer→C01; persistent native transport versus that same one-shot consumer→C08; coreset/full-head comparison→C10. PC/P learning parity is a control and gets no performance reward. C02's Gram isometry, C03's epsilon grid, C04's Pareto scan and C09's namespace/robust-design implementation do not automatically receive performance credit from another consumer. Extra consumers require one explicit `empirical_consumers` declaration on the candidate record.

The stream-versus-one-shot cost event is a separately verified supplemental source produced after the original allocation overhead was observed. It does not modify the frozen primary analyzer, its inputs, or its selection rules. Original C01 slowdown evidence remains intact; C08 compares the exact same sampled-head trajectory under a persistent process and receives no independent learning/strength credit. The complete transport, parity and timing contract is in `STREAM157.md`.

## Identity and no repeated-file credit

An empirical event ID hashes namespace, consumer, comparison, estimand, unit, the matched resource/workload `lp_group`, and the sorted unique set of directly supporting raw file SHAs. The analysis producer/plan/input-manifest evidence identity is retained alongside it. Rerunning analysis over the same files, even with a new producer evidence ID, cannot create another outcome update. Changed numeric results for an identical semantic raw event require an explicit correction rather than silently replacing the old event. Before updating, the producer independently hashes every input declared by the analysis, checks producer/protocol/plan/selection identities, and verifies planned raw coverage.

A separate component ledger keys each raw file within its semantic context. Partial reuse in a newly assembled event closes the update gate until an incremental analysis is supplied. The same file can legitimately support different estimands, such as cost and heldout loss, but this shared source remains visible and is never called an independent trial. Existing parent/ancestor state and the inherited evidence dictionary are preserved unchanged.

Immutable event records and complete materialization snapshots are stored under `RUN/harness157`. Public JSON files point to the current materialization. Repeated invocation returns the original materialization receipt; it does not overwrite original elapsed/CPU costs with the shorter cost of reading cached results.

An event can have completed raw experimental evidence before its named candidate is admitted at its coding stage. At C08, for example, a future C10 coreset event is retained in a separate immutable deferred ledger with zero priority credit and **no component atoms claimed**. Once C10 is registered, that exact raw semantic event is admitted once into the active ledger and can update only C10. Its original deferral remains preserved. Other events revalidate and deduplicate without a second update. Stage receipts bind the admitted candidate IDs, prior corrections, active/deferred event IDs, and materialized file hashes. The LP may examine a valid unregistered policy column, but that numerical policy comparison cannot admit an empirical candidate reward.

## J9 and C09: actual robust mixture and family sensitivity

For a single matched baseline, consumer/resource/workload and utility unit, let the finite panel give lower bounds `L[f,j]`. Include the same-workload baseline with identically zero gain. Then solve

\[
\max_{x,t}t,\qquad x_j\ge0,\quad\sum_jx_j=1,
\quad \sum_jL_{fj}x_j\ge t\quad\text{for every family }f.
\]

`scipy.optimize.linprog(method="highs")` produces the numerical solution when available. If SciPy is absent, a declared simplex grid with step 1/40 is used only for at most six policy columns and is labelled an approximation. A numerical feasibility check verifies the simplex and baseline lower bound. This is a calculation on the **observed finite-panel bound matrix**, not a future performance certificate.

Events are grouped only by explicit `lp_group` plus namespace/unit. For example, validation-window binding policies against the same legacy baseline at the same resource mode and horizon weighting may share a group. Q/PC and PC/P are not interchangeable baselines. Different learning losses, unverified external compute conditions, and missing families are excluded from an incompatible LP.

For the current cost events, the utility is `1-C_candidate/C_reference` computed at the declared matched cell and then averaged with the specified horizon/lane/family weights. The LP optimizes a linear mixture of that cell-normalized relative saving, not a total arithmetic expected-CPU objective under some different workload distribution. If a later separate group uses a log-cost ratio, its linear mixture instead means expected per-choice log-cost gain; it is not `-log(E[C]/C_reference)`. The JSON labels this distinction explicitly.

Each admissible group is solved again after removing each one of the six families. The output records the distribution change in L1 and the resulting gain on the omitted family. This exposes a mutation that depends on one game family without treating leave-one-family-out sensitivity as a fresh experiment. A 20% exploratory mixture is also emitted, with its actually recomputed lower bound; it is explicitly not called the LP optimum.

## C03/C04: current-gradient epsilon and Pareto consumers

The main sampled-head study uses epsilon=0.2 throughout. After that study, this producer reuses every saved current-gradient Rust stdin record: 23 lanes × 48 steps = 1,104 inputs if the complete planned panel succeeds. Each input is evaluated by the actual native allocator at the fixed grid

\[
\epsilon\in\{0.05,0.1,0.2,0.4,0.8,1\}.
\]

The raw gradient/cost/weight rows are unchanged. Only the diagnostic exploration floor changes. Each native output and invocation CPU/wall time is retained. The replay at epsilon=0.2 must reproduce the stored scaled objective within the declared floating-point tolerance. No alternative epsilon retrains or selects a primary model.

For `p(epsilon)=(1-epsilon)p_star+epsilon*u`, the selected finite grid point minimizes its measured fixed-gradient `J=C*V`. Since 0.2 belongs to the grid, `J_selected<=J_0.2` within numerical tolerance. C04 retains the nondominated `(C,V)` points: a point dominated in both coordinates cannot improve `V+lambda*C` for any `lambda>=0`. The JSON records all choices, selected epsilon, scaled objective ratio and Pareto epsilon set at each actual training step.

The costs `c_i` are the previously measured teacher warmup+query native CPU costs. They are an acquisition-cost proxy already paid during target generation, not the true cost of replaying a saved row. All additional native calls and score/diagnostic setup are measured separately. Consequently this computation establishes finite current-gradient objective/Pareto facts; it does not establish faster learning, lower heldout loss, or a wall-clock advantage for epsilon adaptation.

## Validation and claim gates

The integrated `self-test` covers the prior omission repair, same-raw/new-producer deduplication, context averaging, C08 deferral without atom claims followed by exactly one C10 admission, zero-containing strength intervals, missing-family rejection, equal-family macro consistency, a nontrivial two-family robust mixture, and a dominated Pareto point. These synthetic controls are separate from campaign evidence.

`update --stage C08|C09|C10` requires the exact candidate prefix for that stage and `ANALYSIS157/v1`; the analysis producer owns raw campaign completeness and per-event eligibility, and this producer revalidates all declared source hashes. The update reads all shadow inputs and preserves their exact source identities. Before final publication, the source-bound update receipt must report actual historical/context/payload counts, raw component counts, native diagnostic call counts, robust LP groups and LOFO solves, corrections, nonzero updates, pending admissions and zero-credit strength events. Any missing stage or blocked consumer remains visible rather than being replaced with a planned result. `HARNESS_UPDATE157_C08.json` and `HARNESS_UPDATE157_C10.json` are immutable chronological receipts; the unqualified filename identifies the current materialization.
