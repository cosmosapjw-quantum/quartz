# Origin102 multigame experiment proposal

Status: R02/R04 design informed by completed Origin101 data; no new arena or production implementation has run. Parent fixes the final C-stage interface and plan after R10.

## Discriminating question

Can a separate metacontroller omit the second pair of forced root observations while preserving the explicitly ordered full control's recommendation? Keep a historical old-order policy and half-retention mutation alongside the exact full/sequential comparison. This produces an actual executable information-purchase mechanism, with a weaker mathematical assumption than a calibrated posterior for search visits.

Recommended candidates: D100, H50, IFULL100, SEQ100. Every candidate plays the same evaluator's B32 MCTS in both roles. D100 is the existing order b,b,r,r and delta1; H50 has guard delta1/readout delta.5. IFULL100 and SEQ100 use delta1, the same initial pooled guard and b,r,b,r schedule; only SEQ100 can stop after b,r when the midpoint certificate proves the full-control recommendation. Candidate names/API spelling remain provisional until the parent integrates the R09 contract.

Primary paired contrast: SEQ100-IFULL100. Secondary mechanistic contrast: IFULL100-D100 (order effect). Existing retention contrast: H50-D100. Full/sequential equivalence is conditional on the fixed tree, first-pair observations, deterministic/reset evaluator and absence of tree transfer across real moves. Measure and verify it rather than silently assuming it.

## Fixed evaluators and rules

| Lane | Actual evaluator | Evaluation work | Rules and prior horizon |
|---|---|---|---|
| chess | installed Stockfish, one thread, Hash8 | ucinewgame/isready, position FEN, go nodes24; tanh(cp/400), mate -> sign | OpenSpiel chess; KQK/KRK strata; new-ply horizon96 |
| go5 | installed GNU Go level1, seed1729 | clear_cache, set_random_seed1729, boardsize reset, replay, estimate_score; tanh(margin/8) | 5x5 Chinese rules, komi.5, engine max120, new-ply horizon100 |
| go9 | same GNU Go | same reset semantics, boardsize9 | 9x9, komi.5, engine max240, new-ply horizon160 |
| hex_rollout | four deterministic rollouts, hash(history)-seeded | exact game rollout plies | 5x5, swap=False, horizon25 |
| hex_mohex | installed MoHex static eval-twod | reset/replay, eval-twod b/w; tanh((distance_w-distance_b)/3) | same Hex5 families and rules |
| hex7_rollout | same four-rollout construction | rollout plies | 7x7, swap=False, horizon49 |
| hex7_mohex | same MoHex static construction | GTP commands | same Hex7 families and rules |

MoHex here is an external static evaluator, not full MoHex search. Stockfish nodes24 is a small evaluator workload, not an unrestricted Stockfish-strength claim. Both sides receive the identical lane evaluator and asset hash. Preserve all frozen external executable and pyspiel identities from Origin101; a new model/engine is not needed for this test.

## Prospective family allocation

Retain eight new canonical families per lane, four earlier/four later for Go/Hex and four KQK/four KRK for chess. Start from the same source/rule-based generation recipe with a new predeclared seed. Add MULTIPLAN101 to all prior canonical exclusion sources. Preserve all generation/rejection reasons. Do not condition inclusion on a candidate's score, choice, purchase frequency or future outcome.

Per lane: eight physical B32 selfmirror games plus 4 candidates x 8 families x 2 roles =72 games. Seven lanes give504 physical games. Eight Hex5/Hex7 families are shared across their two evaluators and are not independent game populations. No cross-game pooling of one evaluator call into a common time unit.

Root-only diagnostics on all planned roots can run before full games and are logged separately. They do not select families or refit the policy. C6 preflight can instead use preserved Origin101 roots, so acceptance testing is clearly distinct from prospective outcome evidence. In either case declare precisely which roots were used.

## Resource plan grounded in actual prior receipts

REUSE_MULTI102.json binds14 old raw files by SHA256 and aggregates their recorded query costs without executing any evaluator. Origin101 totals were504 games,10273 moves,316862 game evaluator calls,491 terminal and13 chess censored. Recorded query-wall seconds by lane: chess183.248, go5 125.109, go9 1792.303, Hex7MoHex91.529, Hex7rollout27.641, Hex5MoHex24.185, Hex5rollout7.739. Sum approximately2251.753s; this excludes game-loop/setup overhead. Recorded CPU sum across Python/Rust/external processes is approximately2291.235s.

Go9's first four families consumed about1491.44query-wall seconds in a single old shard. Individual Go9 family times were430.26,622.19,236.22,202.77,103.31,92.17,70.35,35.04s. The old run's two four-family shards underused workers near the end.

Use one family per shard from the start:56disjoint tasks, with the8Go9 families submitted first, then chess,go5,Hex7MoHex,Hex5MoHex,Hex7rollout,Hex5rollout. Each task owns its process group, scratch/log directory and gzip/lock. Six single-thread workers are a grounded default, with no nested BLAS/engine threads. The same prior workload has an ideal totalwork/6 bound of about375s but a maximum-family bound of622s; this is a scheduling estimate, not a prediction that new games will finish in622s. More workers cannot remove a622s family tail without finer preplanned game/role sharding.

A still finer optional schedule splits each family into predetermined game-role tasks, but that complicates mirror reuse and per-task engine startup. One family per shard is the minimal repair of the observed imbalance. It retains the atomic all-arms family for paired analysis and independent failure recovery.

## Measurement and inference

Preserve U=Y-0.01C within each generic lane, where Y is signed terminal payoff and C is own physical calls through terminal or frozen horizon. Report W/D/L/censored, calls, forced simulations, move count, query wall and separate Python/Rust/external CPU. Preserve raw counts even when utility moves in a favorable direction.

Use the same8192 common Dirichlet(1) family weights across paired contrasts. The unit is opening family; roles and evaluator twins do not multiply n. Keep censored Y in[-1,1], and do not cancel unknown future outcomes merely because current prefixes match. Identical completed trajectories are a useful implementation diagnostic, not new independent likelihood credit. MathHarness uses each new family's contrast once and records lane-specific proposals rather than one pooled winner.

A successful SEQ100 mechanism requires actual midpoint stops, prefix/call accounting consistency and matched IFULL100 root recommendations. Whole-game trajectory equality is separately checked. Physical-call savings do not establish CPU savings; run serial matched timing after arena completion. No root replays or timing samples are counted as fresh strength games.

## Integration ownership proposal

Parent/native owner: the new typed engine/controller entrypoint in four_axis.rs and generic binary request parser. Keep existing D100/H50 semantics untouched. Add one shared scalar readout function for full and midpoint endpoint computations so there is one arithmetic authority.

Multigame worker after explicit C-stage authorization: create D102/multi102.py, D102/audit_multi102.py, plans/freezes/locks and RUN/multigame execution files. Reuse evaluator classes unchanged. Replace hardcoded two-shard/eight-family counts with values in the frozen plan, without adding generic machinery beyond this test. Never mutate old D101/100 archives. Parent owns checkpoint/weight/publication code and any NN lane integration.

Important tests: malformed new options rejected before evaluator calls; old binary/old request byte semantics retained; fixed prefix order; pair count increment exactly1 per branch at midpoint and2 when complete; nonpair stats invariant; skipped suffix has0calls; whole-tree snapshots in audit mode agree with compact counters; censor and selfmirror arithmetic retained; new family keys exclude all prior canonical sources.

## Evidence status and scope

Origin101 data reuse is implementation-verified historical evidence. Sequential interval theorem is derived in SEQUENTIAL_PAIR102.md and checked by finite examples. Proposed scheduling and next outcomes are unresolved until executed. These artifacts change no acceptance threshold and make no strong no-go claim. Skill context: physmath-research-loop1.3.0 R02/R04 and POLICY_INTEGRATION; no recursive review/delegation, production mutation, fresh games, fitting, Git changes or deletion.
