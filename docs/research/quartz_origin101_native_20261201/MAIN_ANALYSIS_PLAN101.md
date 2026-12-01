# Origin101 main arena analysis contract

Status: fixed before prospective main outcomes. The arena freeze must include this file, audit_main101.py and all imported runtime/audit project sources. No results are read by contract generation or synthetic self-test.

## Estimands and experimental units

NN uses the same frozen evaluator checkpoint on both sides. The 24 registered opening families comprise 8 early, 8 middle and 8 deliberately immediate-win proof families. Each family uses checkpoints 41, 101 and 211. The primary strength/cost sample is the 16 early/middle families; proof families are a separate structural diagnostic with no primary gene-weight credit. Naturally occurring immediate wins in early/middle openings are retained under their original registered stratum. The three checkpoints and two player roles are repeated measurements within one family, never additional independent families.

NN arms are COMPACT_GEOM, PAID_PRIOR, PC_ADD and PC_JOINT against B32. Each arm plays both roles for every family/checkpoint. One B32/B32 selfmirror is recorded per family/checkpoint. Thus 24 x 3 x (1 + 2 x 4) = 648 physical games, including 432 primary and 216 structural games.

Rapfi arms are D100, H50, D50 and BROAD4 against B128, using the same engine/assets for both sides. There are 16 fresh opening families, two roles per arm and one B128 selfmirror: 16 x (1 + 2 x 4) = 144 physical games. Total main arena: 792 physical games. H50 specifies readout delta=0.5 and guard_delta=1.0. D50 and D100 omit guard_delta and retain their legacy defaults.

For each actual game and designated role, signed payoff is Y = color x terminal winner, conventional score is (Y+1)/2, and own physical evaluator calls are C. Utility is U = Y - lambda C, lambda=0.01 for NN and 0.002 for Rapfi. Prices are controller design choices in dimensionless signed-payoff units per physical call. Payoff, calls, own moves, CPU and wall time are also reported independently. No draws are imputed; these main boards must terminate. Censor handling for the other game arena belongs to its separate contract.

The baseline selfmirror contributes both logical roles from the same physical trajectory. Their average signed payoff is exactly zero, average score exactly one half, and average own calls/CPU equal half the physical game totals. It is not counted as two independent physical games. Average both roles within checkpoint, then checkpoints within family. Across families use equal weight.

## Predeclared analysis

For each lane use 8192 Bayesian bootstrap draws from Dirichlet(1,...,1) over families. PLAN101.bootstrap_seed is used for the 16-family NN primary sample; seed+1 for Rapfi. The same draw matrix is reused across all arms and contrasts within a sample. Report empirical mean, bootstrap posterior mean, central 95% interval, P(delta>0) and P(delta<0). These are empirical-support posterior summaries, not calibrated frequentist confidence certificates. Degenerate/all-zero empirical support stays degenerate and is described as finite-sample evidence, not a proof of population equality.

Report all arm-minus-baseline contrasts and all unordered pairwise contrasts with declared A-minus-B direction. Named mechanistic contrasts are PAID_PRIOR-COMPACT_GEOM, PC_ADD-PAID_PRIOR, PC_JOINT-PC_ADD, H50-D50 and H50-D100. NN proof-only structural sample uses seed+2; early and middle subgroup diagnostics use seed+3 and seed+4; checkpoint disaggregations retain the primary family set and seed. Subgroups/checkpoints are descriptive views of the same evidence and are not extra independent observations. All contrasts are descriptive; there is no multiplicity-adjusted best-arm selection, promotion or P2/A1 claim.

Ratios such as calls per move and CPU per move are ratios of family-averaged totals; bootstrap draws apply to numerator and denominator jointly. Report per-family values and per-checkpoint means for audit and the parent MathHarness update. Only the 16-family NN primary results may be consumed by the main NN weight update.

## Verification and runtime scope

Verify exact locked raw SHA-256 identities, planned game membership with no duplicates, all frozen evaluator/model/source/binary identities, every move and terminal outcome through the independent coordinate-line oracle retained from Origin100, full history prefixes, roles, nonnegative physical counters and exact shard/game totals.

All three fresh candidate NN arms request readout101_audit=True. Full prefix snapshots must therefore be present for active roots. Independently replay the frozen Python controller on these snapshots, compare exact stage, base move, continuation and played move to the native trace, and reconstruct logical calls, physical cache keys/hits, path legality, safe masks and root backup visits. Native score values may differ from Python by declared numerical tolerance; selected move/stop/calls remain exact. Fallback trace identities and reasons are verified. Proof-bypass roots require zero evaluator calls and no readout trace. COMPACT_GEOM retains its earlier compact format; native-only feature data omitted there cannot be replayed from a compact receipt, so its source identity and C06 parity evidence supplement structural trace and cache checks.

The fresh arena CPU/wall measurements include audit snapshot serialization and concurrent host execution. They describe this instrumented arena only and cannot establish compact production speed. The separately preregistered serial paired timing experiment measures compact native versus Python reference and lazy versus full variance; it adds no win credit.

Rapfi request/response receipts are checked with the retained Origin100 verifier for default behavior and verify_guard101 for explicit split guard. Verify same-state incumbent/rival selection, intervals, purchase guard, readout values and physical call ledger. Whole-game H50/D100 trajectory or cost identity is not assumed.

The analysis program does not refit models, edit MathHarness, mutate prices, select new arms or launch games. Any discovered implementation defect is recorded with its original failed log and a scoped repair receipt. Outcome-driven changes to estimands are forbidden.
