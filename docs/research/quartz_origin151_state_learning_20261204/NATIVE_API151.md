# Origin151 typed native state endpoint

Run `RUN/mcts_demo151 --state151`. The process reads one JSON object per line and returns one JSON object per line. Sessions own the complete replayed native state. There is no board-only replacement operation.

## State and identity

`{"cmd":"open","lane":"go9_cn","history":[40,39],"include_features":true}` returns `session_id`, `state_version`, complete typed history, explicit `terminal`, legal descriptors, and optional flat `x256`. The 23 lane names are returned by `{"cmd":"capabilities"}`.

Every legal action has `move_id` (the native packed move), `policy_idx` (the frozen NN coordinate), `display`, and `wire`. These fields are not interchangeable. Chess castling flags remain part of the packed move even when two actions share both display and policy index. Chess960 UCI wire strings use king-to-rook-origin notation.

History accepts packed integer IDs, exact display strings, or descriptor objects such as `{"display":"e2e4","policy_idx":...}`. A descriptor must resolve to exactly one native legal move. Ambiguous historical tokens are unresolved and rejected. The initial defaults match archived training: Chess960 index137, Go komi7.5, Gomoku7 win4, Gomoku9 win5, Hex5 without swap. Optional `initial_options` supports explicit Chess FEN, Chess960 index, or Go komi; FEN origins are labeled snapshots whose history starts there.

`{"cmd":"step","session_id":1,"state_version":2,"move_id":48}` validates the version and exact native action before mutation. Illegal, ambiguous, stale, or after-terminal actions fail atomically. `inspect` and `search` leave state unchanged. `close` explicitly removes a session.

The history digest is FNV1a64 over canonical configuration and typed transcript, explicitly labeled a noncryptographic index. External evidence registries separately use SHA256 for byte identities. A digest is not a proof of game-state equivalence.

## Outcome convention

`outcome_current` belongs to the terminal state's current player. `outcome_first = current_player * outcome_current` belongs to native player+1. Player+1 is White in Chess and Black/X in other families. The receipt also gives `player_plus_one` and an actual Black-perspective `outcome_black`.

A decisive terminal successor can be a loss for the mover. The corrected generic predicate compares the successor outcome after converting to the original mover's perspective. Tactical safety likewise excludes losing terminal transitions. This repairs the reproduced losing Go second-pass false Win/Block.

## Search

Example request:

```json
{"cmd":"search","session_id":1,"state_version":2,"arm":"candidate","iters":16,"seed":151,"model_path":"/absolute/model.bin"}
```

Search builds a fresh same-root MCTS for each request, using the existing QZ139MLP SmallNet, c_puct2, one thread, virtual loss disabled, and a requested fixed iteration cap. The baseline retains the existing root forced-win guard.

| Request arm | Receipt semantics | Controller |
|---|---|---|
| baseline | baseline_PUCT | No meta23 |
| candidate | full_meta23_transfer | Full root Win/Win3/Block/Lost precheck, internal flags23, strict lock |
| generic_meta23 | generic_meta23 | Internal flags23 and strict lock, root precheck omitted |

The transfer path is not the historical NN7 C3LI/A1 byte identity. That evaluator and integration remain a separate frozen comparison. The candidate may stop through an exact root certificate with zero NN calls, but it still pays model loading and certificate CPU/wall cost. Block is not a value certificate. Lost/Win/Win3 values are exact only under the current native game-rule contract.

The response gives the chosen typed action directly, typed policy, actual iterations/root visits, physical evaluator calls including root construction, certificate probes even if no root certificate is found, model loading clocks, search clocks, and meta-lock telemetry. Per-search model loading is deliberate and observable; there is no hidden free cache. Model FNV digest is a local index; benchmark model SHA256 comes from the frozen registry.

## Cost clocks

Every handler, including open/inspect/step/close and error replies, has `operation_process_cpu_ns` from CLOCK_PROCESS_CPUTIME_ID and `operation_wall_ns`. These cover parsing and native execution through receipt construction. Output serialization/transport is timed by the caller. Nested search/model/certificate clocks are subsets and must not be added to operation time a second time. Wrapper process CPU, total request wall, and reaped child CPU provide separate reconciliation.

A timed-out query has no completed native receipt. Physical NN work for that in-flight query remains unknown; external orchestration retains the unanswered request and labels observed NN counts incomplete.

## Bounded certificate revalidation

`certify` requires session ID/version and accepts `max_depth` up to4 and `node_cap` up to1000000. It reads all immediate terminal children, then spends its bounded deeper minimax budget. `value_exact`, `child_exact`, and `support` use the queried state's current-player perspective and align exactly with its native legal list. Unknown remains null. A proven winning child is sufficient for value+1; a lower exact root value requires all children known. No neural value or original historical label fills proof gaps.

`legacy_default_false_winning_moves` identifies immediate decisive successors that the old nonzero-terminal predicate misclassified. The 475 archived exact auxiliary rows are revalidated against this corrected path in the learning slice; raw source rows remain immutable.

## Go adjudication boundary

The native API exposes board, rule, komi, passes, captures, ko/cycle status, score method and terminal raw scores. It does not infer arbitrary dead stones or claim equivalence with GNU Go adjudication. Area scoring counts present stones plus singly owned empty regions; native territory scoring uses its existing local interior heuristic. Japanese cycle void is explicit.

The external panel declares GNU Go final_score as its Go outcome source, preserves dead/alive/seki evidence, native raw scores and board comparison, and labels GNU's result an engine judgment. Korean equivalence is unresolved and unavailable external routes remain listed.

## Fresh native arenas

`QUARTZ151_ARENA_SEEDS=1514101,1514103 RUN/mcts_demo151 --hetero150 LANE arena MODEL_DIR` uses the existing B.bin/Q.bin comparison and fixed B search cap16. The environment is arena-only, validates nonempty unique u64 seeds, and preserves order. Without it the old compiled seed lists remain unchanged. The approved mover-perspective correction still changes affected search decisions; preservation of default seed selection is not a claim of decision-byte identity.

## Verification artifacts

The initial RED_NATIVE_TEST.log was a compile error and is not a behavioral red. RED_NATIVE_TEST_COMPILED.log contains the actual failing losing-pass assertion before the core repair. GREEN_NATIVE_TEST.log records seven passing state/alias/terminal regressions after repair. Release-only accessor compilation failures are separately preserved in BUILD_NATIVE151 logs. NATIVE_API_VALIDATION151.json contains the actual release protocol receipts after the successful build; protocol queries are not counted as benchmark games.
