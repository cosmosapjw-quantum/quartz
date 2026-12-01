# Origin103: parent-aligned metacognitive information purchase

## Scientific decision
Parent-aligned actual continuation targets and a real opt-in same-tree callback replace Origin102's continuation mismatch. Existing PAID_PRIOR is not promoted or replaced. ANCH_PRIOR is a promising free-choice mutation in a single-family divergent pilot. FIXED pair purchase loses net utility relative to that free action; KG only bought the same winning decision with two more calls. No general strength or P2 closure claim.

## Evidence population
- 260 actual historical b/r observation-and-target pairs from 126 canonical families and 520 terminal parent-policy continuations; no independent fresh strength credit. NN models 41,101,211 remain frozen.
- Fresh games: 1584; 1577 terminal, 7 horizon-censored; 17046 moves; 592499 physical evaluations. NN 936, Rapfi 144, seven generic lanes 504. Censor payoff is not assigned a draw; paired role/family uncertainty retained.
- 27 exact parent no-buy smoke comparisons, 24 actual paid pairs. New mcts_demo Rust regression: 690 pass / 0 fail / 89 ignored; external binary unchanged and 202 external preflight requests. Native negative protocol tests 10 actual errors rejected and normal recovery confirmed.
- The auxiliary scheduler executed exactly the planned tail shards using frozen worker and reused verified locks; no new trial identities. Multiple unrelated user research processes remained active.

## Theory and implementation
THEORY103.md proves anchored Gaussian positive part, distinction between parent-relative improvement and pure EVSI, finite-horizon parent performance-difference telescoping, and asymmetric Schur mode decomposition. Wolfram and finite numerical checks in THEORY_CHECK103.json. Same-context derivation and replay; no native independent reviewer available.
The anchor103 callback occurs only after actual PAID_PRIOR k=0 stop and is opt-in. Proof and later-stop routes retain the original parent. Validated safe unresolved b/r, direct signed first return, same node/cache, <=2 extra physical calls. Inherited first-return acquisition becomes an independent information action; it is not a hidden change to evaluator or MCTS baseline.
The joint ridge working model uses parent-policy terminal utility contrast, common and differential returns. OOF splits are canonical-family-disjoint; actual selected development observations and fixed labels are auditable. FULL and DIFF differ by additional conditional covariance channel, not a biological IIT Phi measurement.

### OOF family-weighted model diagnostics
| Mode | buy fraction | fixed net vs parent | KG net vs parent | posterior MSE |
|---|---:|---:|---:|---:|
| DIFF | 0.02843915 | -0.02044974 | -0.00052910 | 0.50729044 |
| FULL | 0.03108466 | -0.02031746 | -0.00058201 | 0.51232657 |

## NN fresh primary subset (20 families, three checkpoints, both roles; 120 games per candidate)
| Arm | W-D-L | Score | Own calls/game | Signed net utility |
|---|---|---:|---:|---:|
| ANCH_PRIOR | 93-0-27 | 0.77500000 | 0.60833333 | 0.54391667 |
| B32 | 60-0-60 | 0.50000000 | 57.20000000 | -0.57200000 |
| FIXED_DIFF | 93-0-27 | 0.77500000 | 1.72500000 | 0.53275000 |
| FIXED_FULL | 93-0-27 | 0.77500000 | 1.75000000 | 0.53250000 |
| KG_DIFF | 93-0-27 | 0.77500000 | 0.62500000 | 0.54375000 |
| KG_FULL | 93-0-27 | 0.77500000 | 0.62500000 | 0.54375000 |
| PAID_PRIOR | 92-0-28 | 0.76666667 | 0.60833333 | 0.52725000 |

Key family-bootstrap contrasts (empirical support only):
| Contrast | Mean delta U | 95% interval |
|---|---:|---:|
| ANCH_PRIOR-PAID_PRIOR | 0.01666667 | [0.00042621,0.05843383] |
| FIXED_DIFF-ANCH_PRIOR | -0.01116667 | [-0.01530846,-0.00703158] |
| FIXED_FULL-ANCH_PRIOR | -0.01141667 | [-0.01578175,-0.00716002] |
| KG_FULL-ANCH_PRIOR | -0.00016667 | [-0.00058434,-0.00000426] |
| FIXED_FULL-FIXED_DIFF | -0.00025000 | [-0.00090663,-0.00000704] |

Raw attribution: [('ANCH_PRIOR', {'equal_history': 143, 'equal_payoff': 143, 'pairs': 144}), ('FIXED_DIFF', {'equal_history': 143, 'equal_payoff': 143, 'pairs': 144}), ('FIXED_FULL', {'equal_history': 142, 'equal_payoff': 143, 'pairs': 144}), ('KG_DIFF', {'equal_history': 143, 'equal_payoff': 143, 'pairs': 144}), ('KG_FULL', {'equal_history': 143, 'equal_payoff': 143, 'pairs': 144})]
Both KG modes bought at the same checkpoint101, family [0,1,14,17], same 14-ply root, free and paid selection agree; m=0.13220543482956, computed pure EVSI=0, two physical calls extra. See REVIEW_RAW103.json.

## External results: H50 retention crossed with exact sequence certificate
| Lane | games | censored | full/early pairs | same trajectory | forced visits saved | physical calls saved | mean utility delta interval |
|---|---:|---:|---:|---:|---:|---:|---|
| Rapfi | 144 | 0 | 32 | 32 | 56 | 53 | 0.00331250 [0.00180274,0.00545709] (BB) |
| chess | 72 | 7 | 16 | 16 | 34 | 17 | [-0.11437499999999973, 0.13562500000000027] |
| go5 | 72 | 0 | 16 | 16 | 8 | 7 | [0.004374999999999962, 0.004374999999999962] |
| go9 | 72 | 0 | 16 | 16 | 94 | 92 | [0.05749999999999983, 0.05749999999999983] |
| hex7_mohex | 72 | 0 | 16 | 16 | 36 | 36 | [0.02249999999999991, 0.02249999999999991] |
| hex7_rollout | 72 | 0 | 16 | 16 | 16 | 16 | [0.009999999999999981, 0.009999999999999981] |
| hex_mohex | 72 | 0 | 16 | 16 | 10 | 9 | [0.005624999999999977, 0.005624999999999977] |
| hex_rollout | 72 | 0 | 16 | 16 | 6 | 6 | [0.0037499999999999617, 0.0037499999999999617] |

Aggregate: 144/144 same histories, 260 forced visits and 236 physical calls saved (actual observed trajectories, not strength samples). Per-lane inference stays separate. Rapfi D100 16W/16L, H50/IFULL50/SEQ50 14W/18L. The certificate survives but H50 strength is not promoted.
Chess censored role values remain intervals even when histories agree; reported utility bounds are conservative. No pooling across Hex evaluator twins.

## Post-frozen-arena constructive mutations
threeway103.py is a separate implemented controller comparing free b, free r and paid pair against the best free action; 10000 analytic/numerical checks, 48 actual historical smoke requests; 67 eligible shadow states no purchases and free choices unchanged. No new fresh strength evidence. evsi_bound103.py and EVSI_BOUND103.md derive a distribution-free conditional moment upper bound and run 22000 finite and tightness cases; all 67 eligible working-model states screen out. The fitted variance is not a true certified upper bound.

## Measured cost
NN 672 queries, 504 measured (historical matched roots); external 180 total, 144 measured. No strength update from timings.
| NN arm | calls/request | mean CPU ms | mean wall ms |
|---|---:|---:|---:|
| ANCH_PRIOR | 1.000000 | 10.187258 | 10.477839 |
| B32 | 33.000000 | 274.317102 | 286.000126 |
| FIXED_DIFF | 3.000000 | 26.503597 | 27.105690 |
| FIXED_FULL | 3.000000 | 26.102587 | 26.621052 |
| KG_DIFF | 1.000000 | 10.611417 | 10.927745 |
| KG_FULL | 1.000000 | 10.276448 | 10.836674 |
| PAID_PRIOR | 1.000000 | 10.095270 | 10.472330 |

| External lane | paired timing requests | calls saved | mean CPU delta ms | mean wall delta ms |
|---|---:|---:|---:|---:|
| chess | 8 | 0 | -12.600656 | -50.849106 |
| go5 | 8 | 0 | 82.246378 | 81.501483 |
| go9 | 8 | 8 | -214.479258 | -231.971288 |
| hex7_mohex | 8 | 0 | 34.876661 | 9.538044 |
| hex7_rollout | 8 | 0 | -5.302973 | -13.092102 |
| hex_mohex | 8 | 0 | -14.013815 | -35.943175 |
| hex_rollout | 8 | 0 | 14.840725 | 14.120223 |
| rapfi | 16 | 0 | 1.466816 | 1.259875 |

CPU and wall are host/workload measurements; unrelated workloads remain active and do not imply uniform latency improvement.

## MathHarness
15 positive inherited masses; normalized bank=16384. Fresh independent source IDs credited once per lock, four correlated NN contrasts not independent likelihoods. Calibration, timing, smoke, shadow and each stage checkpoint are not new strength observations.
| Operator | Delta U signal | Old mass | New mass | Old bank | New bank |
|---|---:|---:|---:|---:|---:|
| HURDLE | 0.011250000 | 1367.948776 | 1482.410556 | 1158 | 1255 |
| INFO_PAIR | -0.011416667 | 1014.314334 | 934.882180 | 859 | 792 |
| INTERACTION | -0.000250000 | 2138.530370 | 2134.714973 | 1810 | 1808 |
| PREDCODING | -0.011166667 | 867.563205 | 801.052480 | 734 | 678 |
| SEQ_CERT | 0.003312500 | 1072.142818 | 1096.082668 | 907 | 928 |

## Remaining obligations
See NEXT103.md and DRIFT103.md. Original effective-budget P2 noninferiority / 30% call reduction and GM double pattern remain open. No repo-wide CI assertion. No native independent reviewer available; separate analysis and negative protocol tests are not an independent research peer review.
The next substantive code target is the opponent-reply tactical information action, not another threshold reduction or relabeling of the same first returns.
