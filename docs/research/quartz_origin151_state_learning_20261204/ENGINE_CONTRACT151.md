# Origin151 native state and external-engine contract

Selected scope: R1–R4 read-only inspection, with the C2 formula–data–code mapping prepared for later execution. Date: 2026-12-04 Asia/Seoul. No source implementation, game, optimizer fit, engine installation, commit, or publication was performed in this slice. Post-R10 implementation remains NOT_RUN.

## R1: calculable question and invariant

Can one history-owned native state interface expose the exact current legal typed moves, feature planes, rule termination and native outcome, and query the existing evaluator/controller/MCTS without lossy board reconstruction? This is the narrow enabling question. The original separate metacognitive controller interacting with MCTS remains intact. Game rules, empirical MCTS N/W, trained model bytes, original datasets, and all interim150 failed/censored records remain preserved.

The inspected worktree is `/home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204`, base `54bc86f45301bb51baab0101cfe648b3dd132d5e`, inspection HEAD `25f09d97e38150879f8d5007225bb29ecb47a851`. Source identities are in the companion JSON. The worktree context explicitly requires R1–R10 before coding.

Native `GameState` already provides the required mathematics: state transition, legal typed moves, terminal predicate, side-to-move outcome, history-aware TT key where implemented, and feature encoding. Existing normal search sessions preserve their `G` across transitions; a new rules engine is unnecessary.

## R2–R3: reused evidence and exact defects

### History and terminal

- `src/game.rs:19–176`: `GameState`; outcome is valid only at terminal and uses the current player's perspective. Black outcome is current_player × outcome.
- `src/mcts_server.rs:4471–4551`: normal SearchSession stores native states and applies actions, but applies a policy index rather than a typed move. An invalid/inactive slot silently returns success.
- `src/mcts_server.rs:4247–4382`: normal search constructs a fresh MctsEngine for each active state. It does not encode terminal status in result nullability.
- `src/mcts_server.rs:3377–3448`: engine-session search can return null when best_move is absent; normal search uses a different result path. Therefore null cannot have a cross-endpoint terminal meaning.
- `src/mcts_server.rs:4804–4902`: board parsers reconstruct snapshots. Go `from_board_with_options` (`src/games/go.rs:387–426`) resets the superko history to the current hash and has no prior board ring. Chess FEN plus repetition hashes does not reconstruct feature board_history. Sequential native replay is necessary for exact historical features.
- `src/games/go.rs:1455–1468,1493–1555` and `src/games/chess.rs:1690–1698,1756ff`: rule/TT identity and evaluator feature history are distinct. A board hash alone is insufficient for either generic equality claim.

Preserved OpenSpiel8 records demonstrate the practical consequence. A benchmark assertion inferred native terminal from `response is None`, while the normal session returns an object even at terminal. The saved final native body is absent. All eight complete histories were subsequently referee-adjudicated, but native-terminal certification remains unresolved for those historical records. New typed receipts close the API obligation prospectively; they do not rewrite those old records.

### Legal-action and Chess960 aliases

Go `idx_to_move` at 1479–1485 checks the index range only. It does not reject occupied, suicide, ko, superko, or terminal-state actions. Calling it is not legal validation. The new boundary must match the requested typed move against `legal_moves()` before applying, reject mutation at terminal, reject inactive/out-of-range sessions, and leave state unchanged after rejected requests.

ChessMove stores a full 16-bit from/to/flags identity (`src/games/chess.rs:104–121`). Both `move_to_idx` (1705–1754) and legacy `to_uci` (162–179) can identify different typed moves with the same value. Source-derived regression fixture: `4k3/8/8/8/8/8/8/5K1R w H - 0 1` has a candidate quiet f1g1 and kingside castling f1g1 with different flags. The castling generator emits king-destination coordinates (1203–1240). This fixture is DERIVED_FROM_SOURCE and must be executed after R10; it is not yet a tested result.

Consequently a typed token must not be merely the dense policy index or this UCI text. Use the complete native move encoding (or a legal ordinal bound to an exact state version), and report policy_idx and human/protocol notation separately. For Stockfish UCI_Chess960 the castling wire move is king-to-rook-origin, requiring an explicit native conversion. The executed move must be the move selected by MCTS, not `idx_to_move(move_to_idx(selected))`.

SmallNet (`src/mcts/hetero139_nn.rs:78–117`) already treats policy aliases correctly by subtracting log multiplicity before typed softmax. Existing dense QIPC evaluation does not implement that same lift. A native SmallNet query is the lightest way to retain exact evaluator semantics for existing 256×32 checkpoints without a global QIPC change.

### Go score counterexamples

The two historical winner disagreements share one 53-ply history, ending 81,81 on 9×9; final captures are Black=1, White=0; final board has 26 Black and 24 White stones. Source receipts and hashes are recorded in JSON.

| Lane | Project Black / White score | GNU Go final_score | Historical project White win |
|---|---:|---|---|
| go9_cn | 29 / 33.5 | B+73.5 | disagrees |
| go9_jp | 4 / 9.5 | B+72.5 | disagrees |

Across all 18 terminal Go scores in the audit, every margin differs and 16 winner signs agree. This is stronger evidence of an adjudication contract mismatch than the two winner disagreements alone.

Native area scoring (`go.rs:1100–1115`) counts present stones plus single-owner empty regions. Native territory scoring (1117–1212) adds prisoners and iteratively removes interior groups with fewer than two adjacent own regions, no neutral region, adjacent opponent, and no edge contact. This is a named local heuristic, not arbitrary-dead-stone proof or full Japanese rule adjudication. Native cycles return outcome 0; the Python Japanese adapter instead exposes void/None for cycle termination. The API must expose the cycle reason if this distinction is material.

For new external Go games declare the adjudication method before play: preserve native rule-terminal and native raw score; separately request and save GNU final_score plus final_status_list dead/alive/seki when supported, full GTP history and rules/komi, exact executable identity, and engine responses. A GNU adjudicated label is an engine judgment, not an exact life-and-death certificate. Do not manufacture an accepted dead-stone set. If the engine cannot supply a compatible verdict, retain an unresolved adjudication instead of inventing a win/draw. Korean rules cannot be silently replaced by GNU Japanese rules. Preserve existing native search rules and label the external objective distinctly.

## R4: constructive map and representative examples

Let h=(m_1,...,m_t) be the legal typed history from an explicit initial configuration, S(h)=T(...T(S_0,m_1),...,m_t), and E(h)=encode_planes(S(h)). The proposed state interface stores S(h) and the transcript; transition performs exactly one native T after legality validation. A read/query operation must not alter S(h). For identical legal histories and configuration, deterministic replay produces identical native rule state and feature bytes by induction on h. This claim does not identify different histories merely because a hash collides.

Use a receipt containing configuration, session/version, transcript identity, native board/TT hashes, encoder revision, legal typed tokens and policy indices, terminal boolean, side to move, and nullable outcome. The rule is outcome=null iff nonterminal or explicitly unresolved/void adjudication; missing response is a transport failure. Terminal receipt requires zero new NN evaluations. State open/step/inspect also require zero NN evaluations; search is an explicit separate operation with physical evaluator counts.

For aliases, let a(m) be policy index and k_a=|{m:a(m)=a}|. Existing SmallNet's lift is

    p_typed(m|s) = exp(z_a(m)) / [k_a(m) × sum_{b with k_b>0} exp(z_b)].

Summing over all aliases recovers the dense action probability. Example: two legal moves share A and one uses B, with equal logits. Correct typed probabilities are (1/4,1/4,1/2); naive duplicate-and-renormalize gives (1/3,1/3,1/3), increasing A's total mass from 1/2 to 2/3. This exact arithmetic is DERIVED, and directly explains the transport variation without claiming any measured strength gain.

The useful candidate idea is **state-preserving computation control**: the controller purchases computation on a history-sufficient state and returns a typed decision while evaluator, exact certificate, and terminal adjudication are reported separately. The information channel cannot recover discarded history or typed flags after a lossy projection, so fixing the representation is a constructive precondition for attributing a measured controller benefit. It is not a performance theorem. In a stochastic-thermodynamic description, the state/history bookkeeping preserves the transition process being modeled; no entropy-production or free-energy performance claim follows merely from receipt validity.

## Minimal post-R10 implementation slice

Preferred bounded extension: a new native `src/mcts/state151.rs` JSON-line/session module, one registration in `src/mcts/mod.rs`, one CLI dispatch in `src/main.rs`, and a Python external-match adapter in the new research directory. Reuse the existing GameState implementations and `hetero139_nn.rs` directly. Existing research modules already reuse gravity/hex/nn with path modules; a new scoped module can follow that pattern without moving or copying game-rule code. No change to legacy protocol semantics is needed.

The new state enum needs TicTacToe, Gomoku, Gomoku15, Go, Chess, Gravity and Hex. Native open/inspect/step/close and explicitly separate search should use the same enum. Accept exact configurations and a typed initial history. A supplied FEN/board fixture must carry snapshot-origin/history completeness; never label it as reconstructed full game history.

For an existing SmallNet model, native evaluation preserves signed hashing and typed alias normalization. The root-certificate call can reuse `meta::tactical_certificate`, and the existing meta configuration/run loops preserve the separate controller. Full C3LI root certificates must be explicitly invoked before engine construction if enabled; generic meta23 currently lacks that root precheck. Root certificate elapsed Instant duration is wall duration, even where old JSON labels it cpu_ns; new reporting should distinguish elapsed wall from measured process CPU.

Small optional Go introspection accessor can expose board, captures, ko, passes, cycle flag, rules/scoring/komi and both native score variants. It must not modify the native outcome algorithm. A Chess helper can expose UCI_Chess960 castling wire notation using private rook-file information. These helpers are the only expected small original-game-source additions; search statistics and policies need no new rule algorithm.

| Missing legacy normal config | Existing constructor | Required extension |
|---|---|---|
| gravity_connect4 | hetero139_gravity::Gravity::initial() | dispatch, native typed legal tokens, replay |
| hex5 | hetero139_hex::Hex::initial() | dispatch; 5×5, no swap, orientation fixed |
| go5_cn | Go::new_with_rules(5,7.5,Chinese) | dispatch using size-dependent actions |
| gomoku9 | Gomoku::new(9) | dispatch; preserve default win length 5 |
| rapfi15 | Gomoku15::new(Freestyle) | explicit alias config and evaluator identity |
| chess960 | Chess::from_960(137) in hetero lanes | explicit start index; legacy normal default is 518 |

Rapfi15 is a configuration/evaluator lane in the Gomoku family, not a seventh independent game family. All 23 configurations remain grouped into six families.

## External programs and smallest compatible match path

| Program/framework | Existing interface and bounded settings | Remaining concrete obligation |
|---|---|---|
| Stockfish | UCI; Threads=1, Hash bounded, nodes512; initial FEN plus full moves | typed Chess/960 wire conversion, native terminal receipt; preserve repetition history |
| GNU Go | GTP --mode gtp --chinese-rules or --japanese-rules --level1 --seed; boardsize/komi/play/genmove/final_score | explicit adjudication receipt, dead/alive/seki evidence; Korean equivalence unresolved |
| Rapfi | existing release pbrain BOARD protocol, rule0/1/4, 100ms, thread_num1; native bridge separately supplies shared NNUE | native legal validation removes Python forbidden-move ambiguity; one observed SIGABRT remains runtime defect to diagnose, never count as loss; Omok/Caro unproved compatibility |
| MoHex | GTP boardsize5, max_games128, max_time1, num_threads1; play/genmove; no swap | new native Hex arbitrary-history path and orientation/swap parity |
| Pons c4solver | -a -b 7x6_small.book; digit history columns1–7; seven action distance scores, -1000 illegal | new native C4 path; select max valid solver score, preserve exact solver evidence and timeouts |
| OpenSpiel2.0.2 | installed pyspiel; existing TTT minimax; connect_four and hex(board_size=5,swap=False) replay | use explicit native terminal receipt; TTT full matches, C4/Hex independent rules checks; full large-state minimax is not implied feasible |

The executable inventory is existing, not newly installed. Paths and identities are in ENGINES150 and the companion JSON. The prior inventory found no KataGo. Compatibility is per game/rules configuration, not a claim that every listed external program can play every lane. No board-size alias or rules substitution is authorized implicitly.

## Targeted regression plan and stop boundary

All listed executions are NOT_RUN for151 until R10 authorization.

1. TTT history [0,3,1,4,2]: explicit terminal=true, current player=-1, current-player outcome=-1, Black outcome=+1; inspect/terminal search uses zero evaluator calls. Apply after terminal must reject without state change. Also reject unknown session, stale version, out-of-range slot/action, malformed input.
2. C4 [0,1,0,1,0,1,0] and Hex5 [0,1,5,2,10,3,15,4,20]: native terminal and OpenSpiel replay agreement; matching intermediate legal sets and board orientation. Full-column C4 rejection.
3. Go sequence containing an occupied action, suicide/ko fixture and terminal passes: reject illegal steps and preserve before/after bytes. Compare replayed features/history-sensitive rule identity with direct native sequence; snapshot equality is a deliberately negative control.
4. Chess960 alias fixture above: distinct packed moves, same policy index, distinct successor states; legal token exact selection, UCI_Chess960 mapping and stale-token rejection. SmallNet dense mass sum and typed multiplicity match.
5. Replay the two preserved Go53 histories through new native API. Save explicit rule terminal and raw native scores separately from preserved GNU scores. New adjudicator queries must be identified as new engine evidence; no retroactive raw-result overwrite.
6. Matched source/model/seed root parity: native SmallNet direct query agrees with existing native evaluator for selected fixtures; one root-certificate and one noncertificate path, actual requested/consumed visits and physical evaluator rows. No synthetic NN budget credit.
7. One bounded actual paired-color match per each available compatible external program/framework before expanding the pre-registered panel. Timeout/crash/incompatibility/censor/adjudication are separate statuses. No install or broad full-campaign rerun needed for this contract.

Positive transition: once the parent freezes R10, implement the complete bounded native API and adapters, run the smallest listed regressions, then use the accepted contracts in the pre-registered actual matches. An unresolved external rules correspondence narrows that panel; it does not block all usable engines or justify replacing the original metacontroller.

## Skill context used

PhysMath Research Loop1.3.0 SKILL.md, POLICY_INTEGRATION.md, THEORY_LOOP.md R1–R4, CODING_LOOP.md C2 and SUBAGENT_MODE.md were read. Applied behaviors: selected-stage boundary; no premature implementation; immutable historical sources; source–formula–code mapping; actual counterexamples; constructive minimal extension; typed identity; finite primary inspection and targeted future regression, without recursive reviews.

## Fresh all-23 post-training arena seed path

Read-only trace: both `--hetero149` and `--hetero150` dispatch to `src/mcts/hetero149.rs`; cli150 sets the existing cycle selector. The `lane` function hardcodes `arena` seed lists at 2649 and 2663: [1504000,1504001] or [1494000,1494001]. The CLI currently accepts only LANE SPLIT [MODEL_DIR]. There is no runtime arena seed interface. Existing profile-arm environment variables do not affect these seeds.

Existing arena semantics to preserve: load B.bin/Q.bin, use native B search for both models, cap16, same seed for each move, fixed opening-depth schedule by seed-list ordinal, two candidate color assignments per opening, at most96 additional plies, and explicit terminal/candidate_wdl=None censoring. The output field named family is the opening seed, not one of the six game families. Distinct CLI/cycle labels are not independent domains. The `arena_native` V path is a different historical experiment and must not be substituted for the trained-model arena.

A narrow C5 addition owned by this slice can accept an optional arena-only runtime seed list, e.g. `QUARTZ151_ARENA_SEEDS=1514000,1514001` for the unchanged CLI. Validate nonempty, bounded count, unique u64 values, and restrict use to split=arena; malformed input must fail explicitly. If the variable is absent, preserve existing seeds and output behavior exactly. Supplied seeds retain their order for the existing opening-depth schedule; do not sort. Record the chosen list in the execution plan and every game's actual typed opening history. No change to training/calibration/acceptance/test seeds, learner, controller, cap, or move limit is needed. A command-line flag can implement the same contract if preferred at R10.

A new seed is not proof of a new information set. Before claim admission, compare explicit initial typed histories/states with the training and historical panels, preserving symmetry equivalence where appropriate and labeling duplicate states. Freeze the list before outcomes; do not replace seeds after seeing strength results. Different seeds can produce the same opening, and one seed repeated across arms/color swaps remains a paired cluster. Regression after R10: absent seed parameter reproduces original opening histories and decisions with timing fields excluded; an explicit old list agrees with that default; a supplied fresh list emits exactly twice its length in planned game receipts per lane; invalid/duplicate/out-of-range input is rejected. These executions are NOT_RUN here.
