# MathHarness158: source-bound mutation priors and empirical scheduling

Date: 2026-12-06 Asia/Seoul. Status: R09/R10 design, not an implemented or tested Origin158 harness. This document fixes the empirical accounting contract before new coding outcomes. Parent157 is HEAD `1675e0d1326eb7316f19efa40052017e042fbf47`.

## 1. Authority, inherited population, and limits

The final157 `MUTATIONS157.json` has 1,091 entries with 1,091 unique context IDs and 20 current157 candidate records. Distinct prefixes `origin158:inherited157:` and `origin158:final157:` yield exactly 1,111 unique historical158 contexts. This count was checked directly from the final source; it counts retained contexts, not 1,111 independently rerun algorithms. Preserve each original record, status, failure pointer, original source and source identity. Original useful mechanisms can be recombined without upgrading the failed whole-candidate status.

Authority files and SHA-256:

| Source | SHA-256 |
|---|---|
| `MUTATIONS157.json` | `aca7b01b3b10096ca961b9f8950606b55410a18c10dc06374e152ee283dc692f` |
| `MATHHARNESS157.json` | `a6365d9cdef8c106ef3047af1c54a8729cfa94a2f46c90434f794ec8b0bd4fe2` |
| `harness157.py` | `c1b9d807e1d934fd3c4ee9ad0c76b8941872c95bffd52c317a2a84b6d205ff05` |

The 22 historical157 events remain source-bound historical evidence. None is a new158 outcome, none increments158 trial counts, and no replay of their raw experiment is required. The 791 scalar entries in157 `source_payloads` are prior values; they must not be described as 791 full-text theoretical documents.

## 2. Candidate metadata versus namespace priors

The common158 stage registration owns candidate identity, stage, operational definition, direct157 parent IDs, older `historical_components`, scientific status, and the separately named global lineage prior. The C08 materializer owns namespace/unit-specific inherited priors and empirical scheduling updates.

For current158 candidate j, namespace nu and exact measurement unit u, define the **declared compatible-parent scheduling prior**

`log_prior[j,nu,u] = 0.25 * mean(parent157.log_priority[nu,u])`.

Only declared direct157 parent IDs that have that exact namespace/unit contribute. Record all parents consulted, compatible parents used, values and source SHA. Older components such as `N153-R06` are ancestry metadata, not unresolved lookups in a157 weight table. If no compatible parent value exists, use zero with the explicit label `no_compatible_parent_namespace_zero_empirical_fallback`. Preserve the global lineage prior in its own field and never substitute it silently for missing empirical units. This transport is a scheduling choice, not a Bayesian posterior or an empirical replication.

The confirmed final157 lookup is `parent_harness['candidates'][parent_id]['namespace_priorities'][namespace][unit]['log_priority']`. The source record also exposes `initial_log_priority`, `empirical_score` and `event_ids`; retain that decomposition in the transported-prior provenance. The transported total can contain both old lineage and old empirical contributions, but neither is a new158 observation. The158 common module's `initial_log_priority`, `log_priority`, `proposal_weight` and `global_prior_scope` remain global lineage fields; C08 adds per-unit `namespace_priorities` and top-level namespace distributions without replacing them.

## 3. New evidence identity, overlap, and exact replay

An event is defined by a canonical semantic tuple: `(origin, namespace, unit, consumer, comparison, estimand, resource_contract, workload_contract, supporting_raw_components)`. Supporting raw components are sorted unique content SHA-256 values plus typed semantic roles. Record the producer source SHA and analysis version separately; formatting or a rewritten summary must not create a new scientific trial. Same semantic event with a changed value requires a named correction/replacement of the original event; it is not a second reward.

Maintain both an event ledger and a raw-component-use ledger. An event can share raw components with a genuinely different estimand, but expose that overlap and the correlation group. Do not treat overlapping summaries as independent trials. Partial component overlap requires a predeclared incremental analysis or a clearly labelled reuse; the count of new independent outcomes cannot increase merely because the analysis has another name.

Sort candidate IDs, event IDs, consumer lists, source atoms and namespace keys canonically. Replaying C08/C09/C10 with identical inputs must preserve artifact bytes, admitted-event count, component count, empirical contribution and the original first-materialization cost receipt. A fast replay invocation must not overwrite the original cost of creating the scientific artifact.

## 4. Stage admission and deferred consumers

Only candidates already registered in the active stage prefix are eligible for empirical updates. New events whose direct consumer is a future candidate are retained as deferred without claiming fresh component credit. Admit a deferred event exactly once after that candidate exists, retain the original observation stage and the later admission stage, and clear it from the current deferred set without erasing deferral history. Candidate counts must be read from the actual registry; if the final plan remains ten theory plus ten coding candidates, C08/C09/C10 prefixes contain 18/19/20 candidates.

Events without a registered direct consumer remain visible diagnostics with zero candidate reward. Do not propagate a positive event to every ancestor, every candidate in an operator class, or every historical context. A mutation consumer receipt links a particular current executable change to particular source components and new observations; it does not assert that the whole historical candidate was rerun.

## 5. Typed estimands and negative evidence

Keep namespaces and units separate. In particular, dimensionless CPU saving, relative test-loss reduction, nats per root, signed terminal utility and reference regret are distinct. Same-update and matched-total-CPU head comparisons also require different resource contracts. M/F and J/F share the same F baseline and are explicitly correlated. Calibration-only teacher-mixture selection must not borrow test or play outcomes.

Compute declared six-family macro summaries by averaging within each game family before averaging the six families; report all23 lane summaries. The larger Go roster must not receive accidental multiplicity weight. Maintain per-seed pairing where applicable and the fixed heldout-reference identity for regret. Training, calibration, test and play identities remain separate.

Retain all negative outcomes. A finite completion interval containing zero gives zero positive strength contribution. That interval is a bound on missing terminal outcomes, not automatically a statistical confidence interval. Unmatched external engines, rule-incompatible routes, oracles, byte-alias controls and implementation invariants cannot become positive matched-strength evidence. The original root-decision/P2 target stays unpromoted unless its separately fixed gate is actually passed.

## 6. Empirical update and scheduling probability

Within an explicitly compatible `(candidate, namespace, unit, resource contract)` context, aggregate the finite panel using the predeclared paired/family estimator and retain its raw value, bounds, clipping and evidence status. Use a bounded scheduling score, initially `clip(score, -0.25, 0.25)`, and an exploration mixture, initially `rho=0.2`, only as named finite-panel heuristics. Do not sum correlated evidence as a log likelihood. Never add incompatible physical units before clipping.

Use `log_priority = compatible_parent_log_prior + current158_context_score`, or an explicitly documented same-unit aggregation if a context contains several distinct estimands. Re-materializing the same event set recomputes this expression; it does not repeatedly add the same event. Each namespace/unit has its own softmax distribution and uniform floor on its own registered candidate roster. These are research allocation weights, not posterior probabilities that a theory is true.

For a fixed K-candidate roster, p=softmax(ell) and p'=softmax(ell+s) with each actual increment s_j in[-b,b] obey `KL(p'||p) <= b^2/2`. Proof: let `F(t)=log sum_j p_j exp(t s_j)`. Then `KL(p_t||p)=tF'(t)-F(t)`, whose derivative is `t Var_p_t(s) <= t b^2`; integrate from0 to1. With q=rho*u+(1-rho)*p and the same uniform u, joint convexity gives `KL(q'||q) <= (1-rho)*b^2/2`, while every q'_j is at least rho/K. For prior-to-current score increments bounded by0.25 and rho0.2 the bound is0.025 nats. This is a bounded scheduling-drift result, not an optimization or game-performance theorem.

The condition concerns the **actual score increment**. Replacing an old score in[-0.25,0.25] with a new score in that interval can move a coordinate by0.5. Report the appropriate b or center the actual increment to its range. A roster admission changes K and the uniform distribution; report that operation separately instead of applying the fixed-K lemma across it.

## 7. Mutation operators and original-intent watchdog

Preserve the seven inherited operator classes and their exact157 context counts: typed_guard519, teacher_transfer305, lifetime_gate139, proof_to_shadow74, coreset33, pc_cache11, variance_allocation10. Add158 operational operators with concrete inputs and consumers: snapshot gradient centering, fixed-target innovation cancellation, fused exact-refresh update, support-preserving stale proposal, calibration-only teacher simplex, and resource/estimand-specific prior transport. A broad name such as control variate, successor representation, predictive coding, or event trigger is already represented historically and is not itself a new158 invention.

Each stage records what part of the original mechanism is retained, what assumption changed, which old failure remains, which new idea is operationally distinct, and which empirical statement is still unproved. Preserve root anchors15f3a198 and7241ad0c, ordinary interior PUCT, complete paid-compute accounting, and the separate original Gomoku7 P2 gate. Learning quality, transport savings, and correctness checks cannot be relabelled as root-decision strength.

## 8. Coding acceptance witnesses after R10

The meaningful witnesses are: duplicate event with different summary bytes; same event producer replay; partial source overlap; incompatible-unit parent; missing namespace; future candidate admission; replay after deferred admission; changed candidate order; preserved first materialization cost; interval-containing-zero native strength; and shared-baseline correlation. The implementation must materialize the real158 inputs once and show zero fresh credit on exact replay. No new training/game execution is necessary for these accounting witnesses. Full experimental source contracts will be supplied by the core runner before C08 implementation.

## 9. External mathematical-service failure boundary

The literature worker's Wolfram request returned MCP error `-32603: request timed out`. Record it as an environment/service failure with no symbolic result, not as a failed theorem. Separately sourced analytic derivations and the theory worker's local finite arithmetic checks retain their own evidence status and exact source identities. This timeout supplies neither confirmation nor refutation of a mathematical proposition.
