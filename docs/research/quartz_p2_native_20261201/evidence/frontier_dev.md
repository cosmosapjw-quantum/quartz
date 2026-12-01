reference: A1@64  (non-inferiority bound 0.45)
| arm | games | NN evals/move (ref) | ratio | ub95 | score [95% CI] | lb95 | Elo |
|---|---|---|---|---|---|---|---|
| C3@1 | 636 | 3.2 (66.9) | 0.049 | 0.049 | 0.951 [0.936, 0.965] | 0.937 | +516 |
| C3L@16 | 636 | 12.9 (67.1) | 0.192 | 0.195 | 0.954 [0.939, 0.969] | 0.942 | +528 |
| A1@16 | 636 | 19.5 (64.6) | 0.302 | 0.304 | 0.513 [0.475, 0.552] | 0.480 | +9 |
| C3L@32 | 636 | 23.2 (67.1) | 0.345 | 0.351 | 0.940 [0.920, 0.958] | 0.925 | +479 |
| A1@32 | 636 | 34.7 (64.4) | 0.538 | 0.541 | 0.484 [0.448, 0.520] | 0.453 | -11 |
| C3L@64 | 636 | 45.6 (67.1) | 0.680 | 0.687 | 0.934 [0.914, 0.953] | 0.917 | +460 |
| PUCT@64 | 636 | 63.7 (64.6) | 0.986 | 0.991 | 0.516 [0.476, 0.558] | 0.481 | +11 |

equal-strength cost: cheapest non-inferior arm C3@1 at ratio 0.049 (ub95 0.049)
dominance (cheaper or equal cost, score CI strictly above): C3@1 dominates A1@16; C3@1 dominates A1@32; C3@1 dominates PUCT@64; C3L@16 dominates A1@16; C3L@16 dominates A1@32; C3L@16 dominates PUCT@64; C3L@32 dominates A1@32; C3L@32 dominates PUCT@64; C3L@64 dominates PUCT@64
