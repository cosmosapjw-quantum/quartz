# Origin100 main arena analysis

Status: implementation-verified. All 528 planned terminal games passed completeness, independent board replay, receipt/call accounting and frozen controller checks.

Both lanes use twelve opening-family clusters. NN's three checkpoints and both colours are averaged inside each family. Baseline mirror games are counted once physically and use both seats for colour-balanced cost. Net is signed terminal Y minus the lane's price times own physical calls; displayed score is (Y+1)/2.

The 5,000 Dirichlet(1) Bayesian-bootstrap summaries are conditional on these empirical families. The lower endpoint is the 2.5% posterior quantile, not a frequentist guarantee or a non-inferiority certificate.

## NN

| Arm | Score | Own calls/game | Own moves/game | Calls/move | CPU ms/game | CPU ms/move | Wall ms/game | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B32 | 0.5 | 80.2083 | 4.13889 | 19.3792 | 278.97 | 67.4022 | 283.831 | -0.802083 |
| COMPACT_GEOM | 0.805556 | 1.22222 | 3.19444 | 0.382609 | 5.69223 | 1.78192 | 5.74832 | 0.598889 |
| SAFE_PRIOR0 | 0.680556 | 1.625 | 4.76389 | 0.341108 | 8.23917 | 1.72951 | 8.33963 | 0.344861 |
| PAID_PRIOR | 0.819444 | 1.19444 | 3.125 | 0.382222 | 8.27722 | 2.64871 | 8.30451 | 0.626944 |
| PC_ADD | 0.819444 | 1.15278 | 3.15278 | 0.365639 | 8.55853 | 2.7146 | 8.68993 | 0.627361 |
| PC_JOINT | 0.819444 | 1.16667 | 3.20833 | 0.363636 | 10.1212 | 3.15467 | 10.4899 | 0.627222 |

| Paired contrast (A − B) | Δ score | 95% posterior interval | Δ net | 95% posterior interval | P(Δ net > 0) |
|---|---:|---|---:|---|---:|
| COMPACT_GEOM − B32 | 0.305556 | [0.191191, 0.404757] | 1.40097 | [0.877348, 1.84823] | 1.0000 |
| SAFE_PRIOR0 − B32 | 0.180556 | [0.0997398, 0.268108] | 1.14694 | [0.713981, 1.55157] | 1.0000 |
| SAFE_PRIOR0 − COMPACT_GEOM | -0.125 | [-0.227922, -0.0463029] | -0.254028 | [-0.46043, -0.0955166] | 0.0000 |
| PAID_PRIOR − B32 | 0.319444 | [0.198858, 0.421227] | 1.42903 | [0.889405, 1.8859] | 1.0000 |
| PAID_PRIOR − COMPACT_GEOM | 0.0138889 | [0.00043188, 0.048496] | 0.0280556 | [0.000968378, 0.0976627] | 0.9924 |
| PAID_PRIOR − SAFE_PRIOR0 | 0.138889 | [0.0529236, 0.245289] | 0.282083 | [0.10835, 0.496106] | 1.0000 |
| PC_ADD − B32 | 0.319444 | [0.198858, 0.421227] | 1.42944 | [0.889407, 1.88665] | 1.0000 |
| PC_ADD − COMPACT_GEOM | 0.0138889 | [0.00043188, 0.048496] | 0.0284722 | [0.00154267, 0.09778] | 0.9994 |
| PC_ADD − SAFE_PRIOR0 | 0.138889 | [0.0529236, 0.245289] | 0.2825 | [0.10953, 0.496696] | 1.0000 |
| PC_ADD − PAID_PRIOR | 0 | [0, 0] | 0.000416667 | [-0.00108652, 0.00254627] | 0.6656 |
| PC_JOINT − B32 | 0.319444 | [0.198858, 0.421227] | 1.42931 | [0.889576, 1.88584] | 1.0000 |
| PC_JOINT − COMPACT_GEOM | 0.0138889 | [0.00043188, 0.048496] | 0.0283333 | [0.00143335, 0.0975974] | 1.0000 |
| PC_JOINT − SAFE_PRIOR0 | 0.138889 | [0.0529236, 0.245289] | 0.282361 | [0.109485, 0.495969] | 1.0000 |
| PC_JOINT − PAID_PRIOR | 0 | [0, 0] | 0.000277778 | [-0.00108763, 0.00245292] | 0.5556 |
| PC_JOINT − PC_ADD | 0 | [0, 0] | -0.000138889 | [-0.000868564, 0.000349843] | 0.3234 |

## RAPFI

| Arm | Score | Own calls/game | Own moves/game | Calls/move | CPU ms/game | CPU ms/move | Wall ms/game | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B128 | 0.5 | 943.042 | 10.1667 | 92.7582 | 276.271 | 27.1742 | 284.343 | -1.88608 |
| Q64 | 0.458333 | 412.958 | 10.8333 | 38.1192 | 178.848 | 16.5091 | 189.735 | -0.90925 |
| GUARD99 | 0.458333 | 375.333 | 9.54167 | 39.3362 | 143.279 | 15.0161 | 151.206 | -0.834 |
| D50 | 0.416667 | 460.75 | 11.25 | 40.9556 | 182.197 | 16.1953 | 191.411 | -1.08817 |
| D100 | 0.458333 | 375.333 | 9.54167 | 39.3362 | 138.249 | 14.489 | 147.358 | -0.834 |
| BROAD4 | 0.5 | 437.208 | 10.7083 | 40.8288 | 165.809 | 15.4841 | 174.294 | -0.874417 |

| Paired contrast (A − B) | Δ score | 95% posterior interval | Δ net | 95% posterior interval | P(Δ net > 0) |
|---|---:|---|---:|---|---:|
| Q64 − B128 | -0.0416667 | [-0.143999, -0.00103129] | 0.976833 | [0.508488, 1.55679] | 1.0000 |
| GUARD99 − B128 | -0.0416667 | [-0.143999, -0.00103129] | 1.05208 | [0.609282, 1.55907] | 1.0000 |
| GUARD99 − Q64 | 0 | [0, 0] | 0.07525 | [-0.0746182, 0.225043] | 0.8492 |
| D50 − B128 | -0.0833333 | [-0.202933, -0.0122975] | 0.797917 | [0.466603, 1.18073] | 1.0000 |
| D50 − Q64 | -0.0416667 | [-0.139497, -0.00128416] | -0.178917 | [-0.689858, 0.119069] | 0.1816 |
| D50 − GUARD99 | -0.0416667 | [-0.139497, -0.00128416] | -0.254167 | [-0.640224, -0.0683693] | 0.0000 |
| D100 − B128 | -0.0416667 | [-0.143999, -0.00103129] | 1.05208 | [0.609282, 1.55907] | 1.0000 |
| D100 − Q64 | 0 | [0, 0] | 0.07525 | [-0.0746182, 0.225043] | 0.8492 |
| D100 − GUARD99 | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| D100 − D50 | 0.0416667 | [0.00128416, 0.139497] | 0.254167 | [0.0683693, 0.640224] | 1.0000 |
| BROAD4 − B128 | 0 | [-0.121128, 0.115125] | 1.01167 | [0.514949, 1.62083] | 1.0000 |
| BROAD4 − Q64 | 0.0416667 | [0.00114256, 0.139142] | 0.0348333 | [-0.0450904, 0.195469] | 0.6558 |
| BROAD4 − GUARD99 | 0.0416667 | [0.00114256, 0.139142] | -0.0404167 | [-0.187393, 0.10898] | 0.2870 |
| BROAD4 − D50 | 0.0833333 | [0.0111483, 0.201183] | 0.21375 | [-0.0749408, 0.706364] | 0.8946 |
| BROAD4 − D100 | 0.0416667 | [0.00114256, 0.139142] | -0.0404167 | [-0.187393, 0.10898] | 0.2870 |

## Implementation and resource evidence

Physical totals: `{"calls": 205393, "families": 48, "games": 528, "moves": 5445}`.

D100 versus GUARD99: exact terminal-history and per-root physical-call parity passed in all 24 paired colour/family games. Readout values are compared at floating-point tolerance 1e-11; game/move/call identities are exact. This equivalence is not a second independent strength sample.

NN diagnostic readouts: `{"B32": {"calls": 24123, "moves": 1450}, "COMPACT_GEOM": {"calls": 88, "moves": 230}, "PAID_PRIOR": {"active_readouts": 71, "calls": 86, "changed_from_same_state_GEOM": 20, "moves": 225, "paid_alternative_root": 0, "proof_bypass": 154, "stage_0": 56, "stage_1": 15}, "PC_ADD": {"active_readouts": 70, "calls": 83, "changed_from_same_state_GEOM": 17, "moves": 227, "paid_alternative_root": 0, "proof_bypass": 157, "stage_0": 57, "stage_1": 13}, "PC_JOINT": {"active_readouts": 70, "calls": 84, "changed_from_same_state_GEOM": 18, "moves": 231, "paid_alternative_root": 0, "proof_bypass": 161, "stage_0": 56, "stage_1": 14}, "SAFE_PRIOR0": {"calls": 117, "moves": 343}}`.

Rapfi diagnostic readouts: `{"B128": {"base_calls": 131334, "moves": 1494, "physical_calls": 131334}, "BROAD4": {"active": 184, "base_calls": 9795, "cell_0": 96, "cell_1": 25, "cell_2": 27, "cell_3": 36, "changed_from_incumbent": 9, "extra_calls": 698, "extra_visits": 736, "moves": 257, "physical_calls": 10493, "proof_bypass": 73, "purchased": 184, "skipped": 0}, "D100": {"active": 159, "base_calls": 8490, "cell_0": 90, "cell_1": 21, "cell_2": 22, "cell_3": 26, "changed_from_incumbent": 30, "extra_calls": 518, "extra_visits": 532, "moves": 229, "physical_calls": 9008, "proof_bypass": 70, "purchased": 133, "skipped": 26}, "D50": {"active": 192, "base_calls": 10326, "cell_0": 104, "cell_1": 28, "cell_2": 26, "cell_3": 34, "changed_from_incumbent": 46, "extra_calls": 732, "extra_visits": 748, "moves": 270, "physical_calls": 11058, "proof_bypass": 78, "purchased": 187, "skipped": 5}, "GUARD99": {"active": 159, "base_calls": 8490, "cell_0": 90, "cell_1": 21, "cell_2": 22, "cell_3": 26, "changed_from_incumbent": 30, "extra_calls": 518, "extra_visits": 532, "moves": 229, "physical_calls": 9008, "proof_bypass": 70, "purchased": 133, "skipped": 26}, "Q64": {"base_calls": 9911, "moves": 260, "physical_calls": 9911}}`.

## Limits

- Twelve opening families per lane; all checkpoints/roles clustered within family. No P2/non-inferiority or best-arm promotion claim.
- Bayesian-bootstrap intervals condition on empirical family support and are not calibrated frequentist guarantees or a complete model of population uncertainty.
- All pairwise contrasts are descriptive; no multiplicity-adjusted selection or confirmatory rejection is performed.
- CPU and wall measurements are retained separately and describe these concurrent host runs; arithmetic time outside execution boundaries is excluded or included according to each frozen wrapper.
- Compact GEOM omits native-only safe-mask snapshots; its hash-pinned native decisions and present fallback snapshots are audited, while new NN controllers carry full prefixes and are replayed offline.
- Safe denotes the native proof mask and the registered game's legality; it is not an optimal-play or terminal-value certificate.
- D100/GUARD99 same-path equality is implementation evidence; it does not add independent strength samples.
- No outcome-driven refit, gene mutation, price change, arm selection or MathHarness weight edit is performed by this script.

The JSON preserves every actual family-level metric and paired difference, plus checkpoint-disaggregated diagnostics. No arm is selected, refitted or promoted by this analysis. Source/evidence identities are in the JSON provenance section.
