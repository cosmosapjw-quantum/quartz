# Origin99: resident-tree targeted allocation and retained evidence

Parent a97835f578ce60494c266bd674767c08be483ce9. Research-only opt-in. Original QUARTZ theory 15f3a198, TAI PRD 3bcaa435 and THESIS 7241ad0c revisited. P1 resource-rational metacognition preserved by targeting and stopping within actual MCTS. P2 A1/NI remains untested, P3 human signatures untested, P4 measured. Literal zero-tunable aspiration not established. FEP/IIT-inspired Fisher/interaction and risk features are predictive hypotheses, not physical or neurological identification.

## Theory and executable result
For bounded actor-frame samples in [-1,1], pooled q'=(w+k*z)/(n+k) lies in [(w-k)/(n+k),(w+k)/(n+k)]. If incumbent lower bound >= rival upper bound, strict pooled switch impossible; monotone proof clamp preserves range. Exact finite readout theorem, not a minimax theorem, no IID assumption. 164025 rational cases, 33300 certified; Wolfram identity residual 0. Native guard uses conservative strict 1e-10 gap, not certified global floating error. No cross-move tree reuse, fixed evaluator and deterministic continuation needed for same path claim. Source: Kaufmann/Koolen BAI-MCTS (2017) assumes fixed stochastic leaf oracles; Tolpin/Shimony simple regret MCTS (2012) motivates terminal allocation. No transfer of their PAC guarantees.

Implemented resident_pair99 in shared MctsEngine, Rapfi and generic opt-in endpoints. Two serial targeted visits per arm, max4 extra evaluations; broad comparator exactly4 unconstrained visits. Old fresh child path up to6 evals (two initialization calls). Actual visit, sum and evaluator deltas checked; third arm unchanged in pair modes. Incremental and pooled estimators differ, no claim that fresh/resident samples are identical. Prior binary red, release binaries green Hex 33+4 and Rapfi40+4; source and binary locks recorded. Proof-admissible rival/clamp for Rapfi. No production default changes.

## Development and mutations
Reused 116 NN rows/81 labeled challengers, 105 old Rapfi paired labels (215 exposures) with exact fixed Q64 continuations and prior telescope evidence separately typed. Actual resident replays plus 16 new first-eligible states in eight DEV families and 32 forced continuations: 121 comparisons, 140977 measured calls. Pool/guard match 121/121, 18 skips. Bayesian working posterior family-weighted zero pseudo-family shrink; old OOF inc +.004868, guard -.002474; selected RES_LEARN inc mask11. New DEV local utility STOP0, INC-.7205, POOL+.06175, GUARD+.06275, LEARN-.72. New local proposal weights updated once; old replays not independent credit. Actual latest bank weighted mutations N0 INTERACTION+DIAG_LCB+SHORT and N1 CORE+NET_LCB+SHORT from MUT0/MUT1; old OOF zero changes. Python callback experimental path, not ported to native this cycle. Both frozen prior to arena.

## Main independent-family arena
768 terminal games including mirrors, 10163 moves, 551529 calls. NN: 16 new families, three identical frozen checkpoints and paired seats, 96 games per candidate and 48 mirrors. Rapfi: 16 fresh ARENA families,32 games/candidate and16 mirrors; identical NNUE in both seats.

| NN arm | score | own calls/move | own calls/game | CPU ms/move |
|---|---:|---:|---:|---:|
| B32 |.5|17.769231|60.15625|53.660300|
| COMPACT_GEOM |.84375|.284091|.78125|1.161539|
| SAFE_PRIOR0 |.739583|.363636|1.458333|1.900248|
| M3_NATIVE |.84375|.318352|.885417|1.346603|
| N0 |.84375|.284091|.78125|1.625809|
| N1 |.84375|.284091|.78125|1.833748|

Both mutants match every GEOM path (192 total) and cost/score, add CPU overhead. No promotion.

| Rapfi arm | score | own calls/move | own calls/game | CPU ms/move |
|---|---:|---:|---:|---:|
| B128 |.5|108.933610|2461.21875|46.388611|
| Q64 |.4375|45.295313|905.90625|20.696076|
| TARGET_ALWAYS |.390625|44.764192|640.6875|25.254208|
| RES_INC |.40625|40.735211|451.90625|15.693142|
| RES_POOL |.484375|43.329016|522.65625|19.205925|
| RES_GUARD |.484375|43.059585|519.40625|20.478949|
| BROAD4 |.484375|45.581614|759.21875|20.272644|
| RES_LEARN |.34375|42.004706|557.875|16.570080|

8000 paired-family bootstrap draws, exploratory marginal intervals. Guard vs Q64 score +.046875 [-.03125,.140625], calls/game -386.5 [-785.862,-108.184], CPU/game -166.894ms [-413.242,2.033], call-priced net+.86675 [.3132,1.60223], time-priced +1.20054 [.32205,2.41356]. Guard vs BROAD4 same point score (delta CI [-.09375,.09375]), net+.479625 [.11199,.88221], CPU/game -90.639ms [-161.458,-28.704]. Guard vs fresh net+.43006 [-.60321,1.50056]. Guard and pool identical all32 paths,27 skips saved104 calls; net+.0065 [.0039375,.009], CPU/game +15.356ms [-7.783,41.659]. Guard is a promising research candidate, not a certified runtime or strength improvement over all alternatives. Guard vs Q64 only 4.94% own call/move saving but 42.66% per game: occupancy and duration matter. RES_LEARN inferior score, no promotion.

## Multi-domain arena
Six completed lanes: 364 game executions,344 terminal,20 chess censored,4368 moves,131342 calls (224 root arm queries,96 old checks included). New Hex7 rollout and MoHex valid and completed. Go9 partial: 4 roots,28 arm queries,12 old checks,4 censored games,120 moves,5394 recorded calls. GNU Go EOF during estimate_score on later game, stderr suppressed by inherited adapter, exact cause unresolved. No new complete paired family credit. Preserve partial raw and failure, no assertion of OOM. Six lanes recovered without rerunning completed games; all available trajectories/receipts audited. Stockfish16 shallow NNUE, reset GNU Go, deterministic four rollouts, MoHex two-distance evaluator only. Six fresh families per existing lane, two game families per Hex7 lane; shared Hex positions across evaluators. Chess KQK legal preflight,48 ply censor. Own observed costs of censored games not full game costs.

| lane | PL32 score | FRESH | RES_INC | RES_POOL/GUARD | BROAD4 | PL32/guard calls/game |
|---|---:|---:|---:|---:|---:|---:|
| chess |[.333,.667]|[.375,.625]|[.417,.583]|[.375,.625]|[.375,.625]|330.667/339|
| Go5 |.5|.5|.5|.5|.5|102.917/157.583|
| Hex5 rollout |.5|.5|.6667|.5|.5|68.333/63.25|
| Hex5 MoHex |.5|.5|.4167|.5|.75|120.583/118|
| Hex7 rollout |.5|.75|.5|.5|.5|95/94.75|
| Hex7 MoHex |.5|.25|.5|.25|.5|88.25/116|

Guard/pooled path identity across 56 games, saved58 calls (10,0,2,8,4,34 by rollout5,MoHex5,rollout7,Go5,MoHex7,chess). Together with Rapfi:88 paths,162 calls. No universally best readout; Go5 PL32 remains economic, Hex5 MoHex broad favorable point score, Hex5 rollout inc favorable score, Hex7 tiny panel. Chess full bounds overlap, no strength inference; four complete matched families only for exploratory contrasts. Different evaluator work units and board sizes not pooled. Existing multigame lambda .01 retained for historical proposal comparability; Rapfi .002, NN .01; separate time surcharge .002 utility/ms exploratory. These are dimensionless resource preferences not currency/FLOP.

## Timing, review and weights
15 eligible Rapfi families, one active reached root each, 2 repeats x6 arms,180 queries,10018 calls. Initial 16-family assumption failed before timing (one all-proof family); actual eligible scope recorded. Average calls Q64 52, fresh58, inc/pool/guard56, broad55.933; CPU ms 14.919/18.646/21.738/16.340/21.474/16.415 respectively. No guard skips on these selected roots. Resident pooled faster point than fresh but guard itself not a CPU win. Host not reserved.

Final regression main682 passed/89 ignored, generic554 passed/16 ignored, zero failures. Same-context review root receipts528,150 callback stages,192 NN paths; both actual mutation lineages, four NN credit tokens, 15 raw shards and source/binary hashes verified. Build warnings122/15 not individually audited. No native independent subagent.

MathHarness cumulative NN bank 16384 unchanged numerically because matched NN phenotype outcomes coincide. Three distinct new evidence IDs: local Rapfi first DEV, fresh arena, multi resident; updated local/whole Rapfi and separate lane/size proposal masses. Old TARGET mass split across three variants, direct preserved inactive; Hex7 new neutral priors, Go9 blocked no complete-family credit. No duplicated pooled twin or timing credit. All stage snapshots preserved; numeric change only with new comparable evidence.

Locked successful metered count839260 calls (140977+551529+131342+5394+10018), excluding smoke and incomplete failed attempt. Arena 1136 executed games (1112 terminal,24 censored); 32 additional terminal forced continuations,16 DEV screening episodes. Replays not independent outcomes. Keep GEOM/Q64 incumbents; retain RES_POOL/RES_GUARD for larger paired holdout and native receipt simplification. No P2 certification, no full-strength external engine claim, no Go19 generalization or cloud sync verification.
