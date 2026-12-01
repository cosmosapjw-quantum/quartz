# Origin101 main analysis

Status: independently replayed and source/evidence identities verified.

The NN main sample contains 16 opening families. Eight deliberately immediate-win families are reported separately as structural evidence. Rapfi uses 16 families. Checkpoints and player roles are averaged within each family.

## NN

| Arm | Physical games | Score | W-D-L logical seats | Own calls/game | Own CPU ms/game | Signed net |
|---|---:|---:|---|---:|---:|---:|
| B32 | 48 | 0.5 | 48-0-48 | 56.7188 | 155.196 | -0.567188 |
| COMPACT_GEOM | 96 | 0.739583 | 71-0-25 | 0.572917 | 2.37528 | 0.473437 |
| PAID_PRIOR | 96 | 0.75 | 72-0-24 | 0.5625 | 2.41515 | 0.494375 |
| PC_ADD | 96 | 0.75 | 72-0-24 | 0.5625 | 2.36638 | 0.494375 |
| PC_JOINT | 96 | 0.75 | 72-0-24 | 0.572917 | 2.52633 | 0.494271 |

| A minus B | Delta score | 95% posterior interval | Delta net | 95% posterior interval | P(delta net > 0) |
|---|---:|---|---:|---|---:|
| COMPACT_GEOM - B32 | 0.239583 | [0.125954, 0.355214] | 1.04062 | [0.551017, 1.5383] | 1.0000 |
| PAID_PRIOR - B32 | 0.25 | [0.131965, 0.369227] | 1.06156 | [0.562434, 1.56986] | 1.0000 |
| PAID_PRIOR - COMPACT_GEOM | 0.0104167 | [0.000280052, 0.0372807] | 0.0209375 | [0.000562904, 0.0749342] | 1.0000 |
| PC_ADD - B32 | 0.25 | [0.131965, 0.369227] | 1.06156 | [0.562434, 1.56986] | 1.0000 |
| PC_ADD - COMPACT_GEOM | 0.0104167 | [0.000280052, 0.0372807] | 0.0209375 | [0.000562904, 0.0749342] | 1.0000 |
| PC_ADD - PAID_PRIOR | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_JOINT - B32 | 0.25 | [0.131965, 0.369227] | 1.06146 | [0.562416, 1.56969] | 1.0000 |
| PC_JOINT - COMPACT_GEOM | 0.0104167 | [0.000280052, 0.0372807] | 0.0208333 | [0.000444732, 0.0747893] | 0.9938 |
| PC_JOINT - PAID_PRIOR | 0 | [0, 0] | -0.000104167 | [-0.000369084, -2.61203e-06] | 0.0000 |
| PC_JOINT - PC_ADD | 0 | [0, 0] | -0.000104167 | [-0.000369084, -2.61203e-06] | 0.0000 |

## RAPFI

| Arm | Physical games | Score | W-D-L logical seats | Own calls/game | Own CPU ms/game | Signed net |
|---|---:|---:|---|---:|---:|---:|
| B128 | 16 | 0.5 | 16-0-16 | 1111.12 | 278.512 | -2.22225 |
| D100 | 32 | 0.484375 | 15-1-16 | 774.156 | 312.889 | -1.57956 |
| H50 | 32 | 0.546875 | 17-1-14 | 719.312 | 298.784 | -1.34488 |
| D50 | 32 | 0.546875 | 17-1-14 | 722.844 | 279.094 | -1.35194 |
| BROAD4 | 32 | 0.4375 | 14-0-18 | 618.562 | 212.701 | -1.36213 |

| A minus B | Delta score | 95% posterior interval | Delta net | 95% posterior interval | P(delta net > 0) |
|---|---:|---|---:|---|---:|
| D100 - B128 | -0.015625 | [-0.104465, 0.0819769] | 0.642688 | [-0.427631, 1.72395] | 0.8988 |
| H50 - B128 | 0.046875 | [-0.0681812, 0.17463] | 0.877375 | [-0.236087, 1.93531] | 0.9463 |
| H50 - D100 | 0.0625 | [0.00843771, 0.160079] | 0.234688 | [0.0206439, 0.528114] | 0.9852 |
| D50 - B128 | 0.046875 | [-0.0681812, 0.17463] | 0.870313 | [-0.242623, 1.92633] | 0.9454 |
| D50 - D100 | 0.0625 | [0.00843771, 0.160079] | 0.227625 | [0.0154035, 0.51613] | 0.9833 |
| D50 - H50 | 0 | [0, 0] | -0.0070625 | [-0.012319, -0.00311085] | 0.0000 |
| BROAD4 - B128 | -0.0625 | [-0.161994, -0.00892839] | 0.860125 | [0.323597, 1.57932] | 1.0000 |
| BROAD4 - D100 | -0.046875 | [-0.180442, 0.0685984] | 0.217438 | [-0.336733, 1.28412] | 0.6566 |
| BROAD4 - H50 | -0.109375 | [-0.290809, 0.0339923] | -0.01725 | [-0.681687, 1.10076] | 0.3987 |
| BROAD4 - D50 | -0.109375 | [-0.290809, 0.0339923] | -0.0101875 | [-0.67316, 1.10515] | 0.4055 |
| H50 - D50 | 0 | [0, 0] | 0.0070625 | [0.00311085, 0.012319] | 1.0000 |

## NN structural

| Arm | Physical games | Score | W-D-L logical seats | Own calls/game | Own CPU ms/game | Signed net |
|---|---:|---:|---|---:|---:|---:|
| B32 | 24 | 0.5 | 24-0-24 | 0 | 0.0567624 | 0 |
| COMPACT_GEOM | 48 | 0.5 | 24-0-24 | 0 | 0.0536751 | 0 |
| PAID_PRIOR | 48 | 0.5 | 24-0-24 | 0 | 0.0673872 | 0 |
| PC_ADD | 48 | 0.5 | 24-0-24 | 0 | 0.0563668 | 0 |
| PC_JOINT | 48 | 0.5 | 24-0-24 | 0 | 0.0466984 | 0 |

| A minus B | Delta score | 95% posterior interval | Delta net | 95% posterior interval | P(delta net > 0) |
|---|---:|---|---:|---|---:|
| COMPACT_GEOM - B32 | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PAID_PRIOR - B32 | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PAID_PRIOR - COMPACT_GEOM | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_ADD - B32 | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_ADD - COMPACT_GEOM | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_ADD - PAID_PRIOR | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_JOINT - B32 | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_JOINT - COMPACT_GEOM | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_JOINT - PAID_PRIOR | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |
| PC_JOINT - PC_ADD | 0 | [0, 0] | 0 | [0, 0] | 0.0000 |

## Physical verification

`{"calls": 341964, "families": 88, "games": 792, "moves": 6494}`

## Limits

- Sixteen primary NN and sixteen Rapfi families; three NN checkpoints and both roles are within-family repeats.
- Eight deliberately immediate-win NN families are structural evidence only; naturally occurring easy roots remain in their registered primary strata.
- Bayesian bootstrap conditions on empirical family support; its intervals do not certify population guarantees, P2/A1, best-arm promotion or global equivalence.
- All contrasts, strata and checkpoint views are descriptive; no multiplicity-adjusted selection is performed.
- Fresh candidate NN CPU includes full audit snapshot serialization and concurrent host contention; compact production speed is assessed separately by serial paired timing.
- Compact COMPACT_GEOM omits native-only feature snapshots; source hashes, C06 parity and available fallback snapshots supplement its structural/cache audit.
- Native candidate scores are numerically compared on observed full snapshots; this is workload verification, not a universal floating-point proof.
- H50 and D100 may diverge in whole-game trajectories and cost; fixed-state guard equivalence is not whole-game equivalence.
- This audit makes no model, price, policy or MathHarness update.
