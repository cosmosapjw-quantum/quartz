# Origin97: retained baseline and exact candidate-occupancy diagnosis
Parent 61a37a957f132f1eb4e759e66a83be488ff0c09f. Opt-in research only, no default change.

## Theory and drift
Original QUARTZ theory (15f3a198), TAI PRD (3bcaa435), THESIS (7241ad0c) revisited. P1 cost-rational metacognition and actual interaction with unchanged MCTS preserved. Finite performance-difference identity derived using fixed opponent/evaluator and baseline value, exact 5184 toy-tree and 44 propensity cases checked. New policy can preserve already-paid GEOM action, switch to safe prior, or buy one visit; baseline GEOM positive acquisition delegates without change. Utility Y-lambda*C-nu*T, inherited call price and exploratory time price .002 utility/ms, not currency or FLOP count. Same-path deterministic telescope only for Y-lambda*C. FEP/IIT motifs tested as interaction/entropic predictive terms, no literal neuroscience claim. Learned coefficients not literal zero-tunable; P2 A1/NI unchanged and untested; P3 human signatures untested; P4 CPU measured.

## Development and implementation
144 fresh NN baseline games, 90 eligible root0 stops on 362 own roots, 160 forced continuations, 12833 calls. 911 of 967 inherited rows eligible; 15 fresh eligible families. 270 matched timing pairs, 810 calls, median extra full-prefix CPU 2.9263845ms, a proxy not exact native marginal cost. Pooled fit time surcharge .005852769. R0 CORE/MEAN, R1 INTERACTION/MEAN, R2 actual mutation CORE/DIAG_LCB, R3 actual mutation INTERACTION/ENTROPIC; all SHORT. 90 fresh development roots evaluated before pooled refit: zero buys, one action change each R0/R1 with no payoff gain and one extra future call. FISH not separately ablated this cycle.

Rapfi 24 screening episodes, 216 real probe exposures, 107 admitted by pre-frozen .75/.25 probabilities, 16 changed actions, 123 actual continuations and 291866 calls. Weak prior from old first-probe model. Propensity-aware high-context gain +.0488964, low -.0343016, but based on fixed Q96 continuation, not Q64 or new policy occupancy. H96_STATIC uses exact Q64 direct route, no callback; H97 active. NN native model IDs4-7 added; original IDs0-3 retained. Projection numerically verified; prior binary red, release build and green smoke, 3 focused Rust tests. 5316 native/reference pairs on 1329 roots: 4004 eligible, 29 changed recommendations, 0 buys, 236 delegates and 1076 proof pairs; all 4476 callback stages native. Paired eval calls 8952, incumbent comparisons 1119. Actual fitted NN purchase branch never activated on tested histories; unit contract verifies accepted one-visit/delegate state transitions but does not establish learned purchase efficacy.

## Fresh arena
1808 terminal games, 12755 moves, 296985 calls, independently replayed and audited. NN 32 fresh families x three checkpoints, 192 games/arm, 96 mirrors. Rapfi 16 fresh families, 32 games/arm, 16 mirrors. Both seats use the identical evaluator per lane.
| NN policy | score | calls/move | CPU ms/move |
|---|---:|---:|---:|
| B32 | .5 | 17.316342 | 45.152942 |
| COMPACT_GEOM | .890625 | .302239 | 1.095856 |
| SAFE_PRIOR0 | .854167 | .352273 | 1.582652 |
| M3_NATIVE | .890625 | .329710 | 1.257259 |
| MUT1 | .885417 | .379259 | 1.514008 |
| R0 | .890625 | .302239 | 1.157562 |
| R1 | .890625 | .302239 | 1.141755 |
| R2 | .890625 | .302239 | 1.157551 |
| R3 | .890625 | .302239 | 1.138083 |

R0-R3 each 192/192 identical GEOM trajectory/calls/visits/routes; 584 eligible, zero buys or changes, 32 delegates, 1528 proof decisions, 648/648 stages native. M3 vs GEOM priced net -.001042 [-.001458,-.000625]; MUT1 -.015313 [-.038281,-.002969]. R variants add CPU overhead without decision benefit. GEOM vs B32 98.2546% call/move saving, +.390625 score; scoped enriched small-board sample, not P2.

| Rapfi policy | score | calls/move | CPU ms/move |
|---|---:|---:|---:|
| B128 | .5 | 91.035336 | 23.449432 |
| Q64 | .53125 | 35.337884 | 11.880042 |
| Q96 | .5 | 52.339806 | 14.898689 |
| OPTIONS95 | .53125 | 36.844068 | 12.453371 |
| H96_STATIC | .53125 | 35.337884 | 12.371435 |
| H97 | .5 | 43.990354 | 13.913229 |

Q64 call/move saving 61.1822%, net vs B128 +1.025562. H96_STATIC exactly matches Q64 all 32 games; no distinct speedup claim from noisy timing. H97 98 buys/216 probes; OPTIONS95 18/200. H97 vs Q64 priced net -.2704375 [-.539939,-.062680]; time-priced -.323323 [-.631986,-.083776]. OPTIONS95 vs Q64 same score and more calls, net -.032188 [-.057064,-.011187]. 8000 paired-family bootstrap repetitions, exploratory marginal intervals.

## Exact performance difference on H97 occupancy
Replayed Q64 continuation vs B128 at all 311 H97 own roots, including 20 forced continuations on 10 changed actions, 29259 extra evaluator calls. 98 purchases: 88 unchanged, 3 positive/95 negative priced advantages. Added root calls 2415 (2098 on unchanged action), future +912, signed payoff difference -2. Per-game exact identity holds individually in all 32 games; summed numerator 500*(-2)-2415-912=-4327 equals whole-game contrast. Aggregate signed utility -8.654, per game -0.2704375. Local Q96-continuation development evidence cannot transport automatically to Q64 baseline or H97 occupancy. Difference not attributable uniquely to occupancy vs continuation vs estimation; next targeted data must use Q64 reference and distinguish all three. No duplicate credit for this diagnostic.

## Reproducibility and disposition
2144 fresh retained own-root reference comparisons and 96 legacy ID old/new comparisons match; 1536 evaluator calls. Rust mcts_demo release: 681 passed, 0 failed, 89 ignored. 122 build warnings not individually audited; no native independent subagent or full Python/other-bin suite. Total metered calls 643362 (including 2 smoke calls; count across lanes is event count, not common FLOPs). 1808 arena games + 144 NN development games + 160 NN forced + 123 Rapfi dev forced + 20 diagnostic = 2255 terminal game/continuation executions, plus 24 screening episodes. Root replay not independent game sample. No cross-game transfer this cycle.
Every R/C checkpoint carries cumulative latest MathHarness; new C02 local Rapfi, C03 local fresh NN and C07 arena evidence recorded once. C07 retained NN contrast zero because observed policy equivalence, not a performance improvement. No new independent utility contrast in review/telescope. Keep COMPACT_GEOM and Q64. Do not promote R0-R3/H97 or replace incumbents. Native construction and exact failure decomposition remain reusable.
