# Origin98: targeted challenger and cross-game pilot
Parent c80997af8da0c6fe82a5a9bb85e963645d6e2bc1. Opt-in only; no default policy promotion.

## Theory and original motivation
Original QUARTZ theory 15f3a198, TAI PRD 3bcaa435, THESIS 7241ad0c revisited. Finite two-action decision value for known conditional law is half the increase in expected absolute advantage after observing evidence. A sign-constant readout has no instrumental need for the observation; subtract actual computation cost. The finite algebra checks enumerate 2401 Jensen cases (1890 strict) and 10000 exact rational readout choices. Kaufmann/Koolen BAI-MCTS and Mes/Powell/Frazier knowledge gradient are motivational; their IID leaf-oracle and inference assumptions are not transferred to adaptive deterministic NNUE PUCT. FEP/IIT-inspired Fisher/interaction features are predictive hypotheses, not literal cognitive or thermodynamic models. Learned costs violate a literal zero-tunable aspiration. Original P1 metareasoning preserved; P2 A1/NI untested, P3 human signatures untested, P4 measured.

## Development and implementation
NN: 144 new baseline games, 116 eligible of 418 own roots, 81 out-of-shortlist challengers, 267 forced continuations and 18773 calls. Only 4/81 had positive call-priced advantage, 26 negative, one payoff improvement. Actual latest-weight mutations C2=FISH+DIAG_LCB, C3=INTERACTION+NET_LCB; C0/C1 mean controls. OOF local effects tiny; updated proposal weights once. Projection 1200 tests max abs error 2.22e-16. Native IDs8-11 preserve GEOM delegate and proof, no extra evaluator visits. 5540 old/new/reference comparisons, 4588/4588 stages native, 115 changed; calls10323 including incumbent root queries. Fresh arena 1560 own-root reference comparisons, 450/450 stages native, 900 calls. Release mcts_demo regression 682 passed, 0 failed, 89 ignored.

Rapfi: prior 107 admitted broad-cap pairs re-labeled under Q64 continuation, 16 changed actions, 32 forced continuations, 55029 calls; HT mean net Q96 +.01980863 vs Q64 -.08543711, 4 sign changes. Same exposures, not independent new credit. Actual Q64-stop paired child searches, at most 2 visits plus initial evaluation per child, max6 extra physical calls, no reuse of original tree asserted. New DEV 24 episodes, 215 eligible, 105 admitted, 210 forced continuations, 344051 calls; 279 old/new Q64 controls matched (timing fields excluded explicitly). OOF STOP0, ALWAYS+.00528217, LEARN+.03339786, oracle+.31658336. Learned pre mask8/post194 has identical switch readout for both active post cells. Compile redundant observation before arena; 32/32 development matches, exactly192 calls saved, 4174 calls measured for paired replays. Initial mechanical patch, mutable hook compilation, schema-only smoke comparison, time-field audit mismatch recorded; all repaired and scoped verification repeated. No claims of exhaustive numerical or independent native subagent review.

## Fresh Gomoku arena
1432 terminal games (1224 NN incl 72 mirrors; 208 Rapfi incl16 mirrors), 11544 moves,388001 calls. NN 24 fresh families x3 checkpoints x2 colors, 144 games per arm. Rapfi 16 families x2 colors,32 games per arm. Same evaluator within each game.

| NN arm | score | calls/move | CPU ms/move |
|---|---:|---:|---:|
| B32 | .5 |18.269006|55.823264|
| COMPACT_GEOM |.861111|.288265|1.169887|
| SAFE_PRIOR0 |.8125|.354783|1.548170|
| M3_NATIVE |.861111|.341709|1.411041|
| MUT1 |.861111|.357294|1.630711|
| C0 |.861111|.288660|1.186919|
| C1 |.861111|.288660|1.176248|
| C2 |.861111|.288265|1.166419|
| C3 |.861111|.288265|1.209776|

C0-C3 collectively 14 changed recommendations in 418 eligible contexts; no purchases. C0/C1 vs GEOM net +.00006944 [0,.00020833]; tiny cost/game improvement, no reliable CPU or score benefit. C2/C3 equal score and calls. GEOM incumbent stays. M3 and MUT1 net negative vs GEOM.

| Rapfi arm | score | calls/move | calls/game | CPU ms/move |
|---|---:|---:|---:|---:|
| B128 |.5|105.145669|1669.1875|40.188144|
| Q64 |.46875|36.082508|341.65625|11.856683|
| Q96 |.46875|54.393393|566.03125|17.827219|
| H97 |.46875|48.369369|503.34375|16.642787|
| TARGET_ALWAYS |.53125|37.153584|340.1875|16.940746|
| TARGET_LEARN |.40625|41.099751|515.03125|16.400734|
| TARGET_COMPILED |.40625|40.172070|503.40625|14.419893|

8000 family bootstrap reps. TARGET_ALWAYS vs Q64 score +.0625 [0,.15625], call-priced net +.1279375 [-.073439,.3525], time-priced +.042246 [-.197634,.306082], CPU/game +42.845737ms [12.275862,72.907849]. Point benefit not sufficient for promotion; Q64 retained. TARGET_LEARN and COMPILED inferior to Q64. All 32 paired paths identical between learned and compiled, 62 direct decisions eliminated372 physical calls, CPU/game reduction24.822405ms [3.182164,49.272238]. Computation elimination is real, underlying learned policy is poor. TARGET_ALWAYS exact Q64 continuation telescope on 293 reached own roots: 183 buys, 133 unchanged, 50 changed, 100 forced continuations, 173778 diagnostic calls. 20 positive/163 negative advantages; root calls +1098 (798 unchanged), future calls -1145, signed payoff +4. Exact 500*4-1098+1145=2047 matches sum of all 32 game-level identities, net .1279375/game. CPU not part of deterministic telescope. No repeated credit.

## Cross-game extension (user-requested during C09)
New generic opt-in native target98 paired two-child MCTS and no-computation rival direct comparator, proof+vote lock unchanged. Same evaluator per game: Stockfish16 node-limited NNUE chess, reset GNU Go3.8 Go5, fixed four-rollout Hex5, MoHex two-distance Hex5. No full external engine opponent or strength claim. Fresh 8-root panels per lane (Hex lanes share same positions), 3 game families/lane, paired colors and mirror. 160 root arm queries plus96 old/new checks,108 actual games,1203 moves,41392 calls. 101 terminal,7 chess right-censored at 48 plies. Illegal initial chess FEN caught and repaired without using performance; original failure and corrected plan preserved, 397 finite two-ply checks. All final legal trajectories and physical call receipts independently audited. Observed costs of censored chess games are not full-game costs; score bounds, not draw imputation.

| Lane | PL32 score | T32 score | D32 score | PL40 score | PL32/T32 calls per move |
|---|---:|---:|---:|---:|---:|
| Chess |[.333,.667]|[.333,.667]|[.417,.583]|[.417,.583]|22.098/27.111|
| Go5 |.5|.5|.1667|.5|24.15/28.85|
| Hex5 rollout |.5|.6667|.3333|.6667|24.4/25.308|
| Hex5 MoHex |.5|.5|.1667|.3333|24.143/29.048|

B32 score .5 in complete lanes; chess bounds [.333,.667]. T32 actual own buys/switches: chess73/10, Go16/0, Hex-rollout9/2, MoHex18/0. Hex rollout T32 cost/game54.833 vs PL32 61 and PL40 70.333; CPU/game38.354 vs39.698 and47.000. This is promising pilot, not general result. Direct rival reversal weak in three complete lanes. Chess inference unresolved because censoring and only one fully observed paired family. Separate proposal weights from neutral prior using complete family comparisons; one family in chess and three elsewhere, highly exploratory. No pooling with Gomoku or cross-evaluator common compute units. All raw and repaired plans in MULTI_LOCK98/MULTI_AUDIT98. Same-context audit, not external independent reviewer.

## Disposition and counts
Keep GEOM and Q64 incumbents, TARGET_ALWAYS retained as useful scoped Rapfi candidate; prioritize resident-tree targeted search and calibrated decision-specific observation rather than growing broad cap or copying poor learned gate. Multi-game research now mandatory in future loops per user extension (NEXT98). Current cumulative MathHarness98 bank exact 16384 slots; four new evidence IDs, lane-specific proposals. All stage snapshots consume latest evidence or carry forward unchanged where no new comparable results. Metered locked successful run count 1036421 evaluator calls, excluding smoke/failed-attempt calls. Terminal game and continuation executions 2286, plus7 censored and24 Rapfi screening episodes; repeated continuations are not independent outcomes. No P2 certification, full Python test suite, separate subagent, cloud sync, full-strength external engine or larger board generalization. Build warnings 122 not individually audited.
