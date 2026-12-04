# OpenSpiel TTT: separately adjudicated analysis

The frozen eight cells were executed once. Every saved history is a complete legal game, and OpenSpiel plus the existing local TTT referee agree on terminal returns. The frozen runner nevertheless saved all eight as `RULE_INCOMPATIBLE`: its final assertion incorrectly assumed that a normal native session returns null at terminal. Raw results and the frozen script remain unchanged; no game was rerun.

## Conditional game outcomes

| Native arm | Wins | Draws | Losses | Mean match score | Winning-X opportunities converted | Mean score regret |
|---|---:|---:|---:|---:|---:|---:|
| Baseline |1|0|3|0.25|1/2|0.25|
| Generic meta23 subset |1|1|2|0.375|1/2|0.125|

These are `TERMINAL_REFEREE_ADJUDICATED` outcomes, not native-terminal-certified outcomes. The existing native session does not expose the asserted terminal-null contract, and the actual final response bodies were not saved. Native terminal remains unresolved. All 86 recorded OpenSpiel/local rule checks passed; all 17 native query/replay feature checks and physical/logical callback checks passed. Every played action was legal.

Both fixed openings, [0,5] and [2,1], have exact minimax value +1 for X and -1 for O, as already recorded by the original exhaustive helper when OpenSpiel played X. Native-O losses are therefore unavoidable under optimal opposition from these openings. Native-X wins represent conversion of a winning opening, not a win over optimal play from an empty board. Both arms convert one of the two opportunities. On [2,1] as X, baseline loses while candidate draws. Both first choose action0 and give up the forced win; the candidate later preserves the remaining draw.

Regret is opening minimax utility minus realized terminal utility, using utilities -1,0,+1. The baseline incurs2 WDL units total and the candidate1; dividing by2 gives match-score regret. Per-decision regret is derived entirely from adjacent opponent minimax-value receipts and saved terminal returns. No extra minimax query or experiment was performed. The single differing paired cell is a limited conditional observation, not a promotion result.

## Protocol error and provenance

In the frozen `src/mcts_server.rs`, `run_multi_with_eval` retains every `Some(state)` (including terminal state), constructs an engine and invokes `run_and_extract`. `build_result_value` returns an object containing best_move,policy,value and iterations. Null denotes absent/inactive slots, not the asserted terminal condition. Thus the extra assertion in this runner was invalid. The absence of callbacks on the last update is only a cost observation, and was not used to certify native terminal.

Source commit: `7730cae3b7e15756ede88cab3986d4306997f013`. Published plan checkpoint: `55301f08b952b8bd28dda6d56f5a5b76de3e1bf2`. Plan SHA256: `055ff91f974f40673100ae9ae9271d547cec9c5bb38e14eea69cdb6b5327c60c`. Exact helper, environment, binary, model, source and all eight receipt identities are included in the JSON. The same frozen TTT B1507 weights were used by both native arms. This OpenSpiel phase remains separate from the Stockfish/GNU Go/Rapfi80-cell panel.

## Actual costs

| Native arm | Decision NN rows | Transport NN rows | Total NN rows | Native decisions | External minimax calls |
|---|---:|---:|---:|---:|---:|
| Baseline |89|25|114|8|9|
| Generic meta23 subset |36|26|62|9|9|

All eight physical accounting identities pass. Across the phase, 176 actual native NN rows comprise 125 decision rows and 51 setup/advance rows. CPU and wall costs, including external minimax costs, are retained separately per cell and arm in JSON. Native cap16 and exhaustive oracle computation are unequal resource contracts; shared-host serial-stdio latency is not a speedup measurement. No neural training or algorithm modification occurred in this phase.
