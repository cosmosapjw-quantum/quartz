# Origin153 external-driver independent preflight

Review date: 2026-12-04 (client context). Reviewer: `/root/mcts_theory`.

## Decision and evidence status

The initially reviewed adapter contained one concrete path by which an opponent close failure could retain a scored result. It also did not independently bind a fit receipt to the actual learning plan, teacher file and initialization, and its setup CPU field did not distinguish parent-only CPU from child process work. All three findings have now been addressed by the author and independently checked in the deployed source.

**No unresolved blocking issue was found within this bounded preflight of the final source.** This is a source/contract review, not a claim that native build integration, actual fitting, or any of the 76 external games has succeeded. The author reports 65 focused implementation tests passing with exit code zero; I inspected the relevant fixtures and changes rather than repeating that suite. No game, native search, model fitting, old-source edit, or remote-source edit was performed by this reviewer.

The reviewed executable remains gated by the root-owned C06 release, the actual native binary identity, completed model fits and replay/probe prerequisites. This review does not grant or bypass that release.

## Reviewed identities

Remote documentation directory:

`/home/cosmosapjw/quantum/research/quartz_origin153_demand_memory_20261204/docs/research/quartz_origin153_demand_memory_20261204`

| Artifact | Final independently observed SHA-256 |
|---|---|
| `external153.py` (32,260 bytes) | `438ab89048b724e9073fb6ca62e9b7755b6a664a052209e3154cf30b24246d1a` |
| `test_external153.py` (16,685 bytes) | `8f6fb9be4d494984c2286152a6adf5529f3f073f3852b1f91615e76c94826ced` |

The initial external source was `2e0f2aae964ca722c819aba188a92993cb0168e3cf6b9133d89feec9246b7edb`. The intermediate close-failure correction was independently read at `9db000441a0905f2078ff0ec27ad83751899dfd80d8e087637120bc856277527`. The final identities above include the additional fit-provenance and setup-scope changes.

Related source inspected: the immutable `external152.py` helper in the current worktree; the root-owned local `origin153_build/research153.py` to establish the actual learning artifact paths and receipt fields; the current execution contract. The separate driver review remains `DRIVER_REVIEW153.md`.

## Findings and verified corrections

### ER1 — uncertain process termination could retain a score — corrected

The inherited `run_one` catches `opponent.close()` exceptions and records `external_close_error`, but can leave `external_exitcode` absent. Its abnormal-exit check allowed absent/`None` exit codes. The original new `validate_outcome` also accepted `external_exitcode in (None, 0)` for every route. Consequently a terminal or resignation result could keep `native_wdl = 1` after a persistent opponent process failed to close. A transcript reaching a nominal result did not establish clean process termination.

The final adapter defines six spawned routes: Stockfish, GNU Go, MoHex, Rapfi, NN7_X1_policy and Rapfi_NNUE_policy. A scored result now requires native exit code zero, no native close error, opponent exit code zero for these six routes, and no opponent close error. The nonpersistent Pons route and the in-process OpenSpiel route may legitimately omit an external exit code; nonzero codes and close errors still fail.

`adapter_write_once` calls `enforce_process_exits` before saving a scored inherited record. On an issue it mutates the original runner record and the durable copy to `EXECUTION_FAILED`, `native_wdl = null`, and `classification = ambiguous_process_exit`. It preserves the former status and WDL as `preclose_status`/`preclose_wdl`, records the concrete process issues, and recomputes derived win counters with inherited `finalize_counts`. The runner's returned status therefore cannot disagree with the saved receipt. `validate_outcome` independently rejects a scored receipt with the same process-exit problems on resume/summary.

The inspected regression fixtures cover all six spawned routes with missing exit, explicit null exit, and close error despite zero exit; native null/nonzero exit and native close error; and the allowed absent external exit for Pons/OpenSpiel. They assert that tally gives zero wins/draws/losses and one unscored result after downgrade. Author-reported test result: included in the final 65 passing tests. No real opponent failure was induced by this reviewer.

### ER2 — fit identity stopped short of the actual training inputs — corrected

The first version checked the requested lane, first fixed seed 1535101, R arm, completed status, 48 updates, changed final model bytes and final model SHA. These checks did not independently show that the fit receipt belonged to the current research plan and actual teacher/initial files. The root training driver already enforces that chain, but standalone external execution should not accept another plan's same-lane/seed/R receipt merely because its output bytes match.

Final `check_fit` compares each receipt digest to the actual file:

| Fit field | Required actual file |
|---|---|
| `plan_sha256` | current documentation directory `PLAN153.json` |
| `teacher_sha256` | current run `learning153/teachers/{lane}.json` |
| `initial_sha256` | the sibling `init.bin` beside the selected `R.bin` |

The returned model binding preserves these paths and SHA values in `provenance`, as well as the final model and fit-receipt identities. `verify_bindings` recomputes the binding, so post-binding modifications fail. The author added three focused fixtures that exercise both wrong receipt digests and changed actual files. The final deployed source was read directly after this change.

### ER3 — setup CPU scope was ambiguous — corrected by narrowing the label

The setup timer uses `time.process_time_ns()`. Opening replay and specialist probes can spawn children, so that quantity cannot be an all-in CPU total. The final field is `setup_parent_cpu_ns`, with explicit scope stating that native/probe child CPU is excluded and that it is not an all-in CPU total. The interval is specified as immediately before model binding through replay/probes; earlier release/plan preparation is excluded.

This correction makes the scope honest; it does **not** recover unmeasured child setup CPU. Reports must preserve that limitation. The inherited actual-game ledger separately uses parent CPU and child-resource accounting under the one-worker contract; this particular omission does not invalidate its per-game all-in costs. Setup CPU must not be added to game CPU and described as a complete campaign CPU total without separately accounting for excluded work.

## Contract checks

### Private inherited namespace and write ownership

`load_protocols` imports the immutable helper under a private module name. `configure_protocols` redirects only that private module's ROOT/RUN/OUT/BIN, receipt directory, Python path, Native class, validation functions, model path, source binding, plan verification and save/write functions. Other imports of external152 retain their original behavior.

The inherited Native constructor reads its module-global BIN at invocation, so the new binary hook applies even though `LegacyNative` was saved before configuration. The inherited Rapfi runtime and game logs use the new OUT. Inherited summary/probe/audit files retaining a 152-shaped filename are redirected to the new `protocol_receipts` directory, with adapted schema/source metadata. The NN7 inference subprocess still executes the immutable helper file, but its server branch performs inference and stdout communication, not old-run publication.

No old-run write path was found in the executed adapter call graph. The old plan, old learning panel and old inventory are read as source evidence. No old file is rewritten to adapt the new contract. This is a call-graph/source finding, not a filesystem sandbox proof for arbitrary future helper changes; exact helper hashing is what makes it reproducible.

### Source, runtime and model binding

The plan locks the new native binary, adapter, immutable helper, current execution contract, old opening plan, old learning panel, inventory, relevant new native/Python sources, selected external engine/runtime assets and copied Rapfi runtime files. `source_binding` records adapter and helper file identities plus the recorded source commit and native protocol.

Old opening histories and their evidence are compared exactly to the locked original plan. `replay_openings` replays typed moves in the new native process and compares configuration, full history, history digest, player, legal moves, terminal status, action dimension, encoder revision, metadata, raw planes and x256 features. This is an identity/replay control; it does not turn previously exposed roots into fresh held-out data.

Model bindings use the fixed final R model from seed 1535101 for both native arms. They require completed 48-update fits, noninitial output bytes, exact lane/seed/R and file provenance, action-dimension agreement, and an unchanged binding thereafter. Model loading is checked against the native receipt's byte count and declared FNV index; the client separately retains the cryptographic SHA. The noncryptographic digest is not treated as an independent cryptographic certificate. Stat-based cache invalidation detects changed model files at the same path.

### Root-inclusive search budgets and terminal behavior

The two external native arms are `physical153` and `reinvest153`. Both request physical cap 16 and logical safety limit 32. Validation checks the exact arm semantics; nonnegative integer counts with booleans excluded; root-inclusive physical work equal to evaluator calls; root calls at most one; root plus iteration counts equal total calls; work tokens and fresh visits equal logical iterations; zero historical statistic import and stale evaluator hits; and a valid stopping reason.

For a nonterminal response, cap exhaustion requires 16 physical calls. A response below that physical cap must have reached 32 logical iterations and report `logical_safety_cap`. The physical-cap reason has precedence when both limits are reached. Chosen moves must match the typed legal descriptor; policy count and probability mass must conserve the reported fresh visits. The wrapper also rejects a search that changes state identity.

A native terminal root has zero iterations, visits and evaluator calls, empty policy, no chosen move, and `native_terminal`. It still reports the requested physical/logical caps. No model file is required or fingerprinted for this terminal branch. This matches the intended new native endpoint contract, pending actual binary integration.

### Coverage and comparison scope

The frozen design has 76 cells: 19 lane/engine routes, two native colors, and two native arms. There are 18 distinct native lanes and eight engine routes. Rapfi15 appears in both its search-engine route and its separately identified NNUE policy route.

| External route | Lane/engine routes | Cells | Interpretation |
|---|---:|---:|---|
| Stockfish | 2 | 8 | Chess and Chess960 search |
| GNU Go | 7 | 28 | Chinese/Japanese Go sizes in the frozen panel |
| Rapfi | 5 | 20 | Supported Gomoku rule routes and rapfi15 alias lane |
| Pons | 1 | 4 | Gravity Connect Four solver route |
| MoHex | 1 | 4 | Hex5 search route |
| OpenSpiel | 1 | 4 | Tic-tac-toe route; also rule checking where inherited |
| NN7_X1_policy | 1 | 4 | Gomoku7 policy inference, not opponent search |
| Rapfi_NNUE_policy | 1 | 4 | Policy-only specialist, not opponent search |
| **Total** | **19** | **76** | 68 core and 8 specialist games |

Colors and arms within a route share the frozen route seed. Unsupported Korean-Go, Omok and Caro routes remain blocked. The inventory preserves all 15 inherited registry assets and named PATH availability checks. NN7 checkpoint variants 41/101/211 remain explicitly available but unselected variants of a policy route, and `x1_model` remains a byte alias; neither availability nor alias count is converted into executed games or independent engine coverage.

The panel reuses old held-out roots and opponent budgets differ. The source explicitly excludes fresh-independent-population, equal-compute and general-strength interpretations. Policy-only routes do not get `win_after_opponent_search` credit. These are meaningful limits on inference, not reasons to omit the actual diagnostics.

### Failure, censoring and publication semantics

Recognized failures, blocked routes, ply/wall censoring, rule incompatibility and native Japanese cycle-void outcomes must have null WDL. A censored game is not a draw. Scored GNU adjudication additionally requires exact board agreement. Unknown/incomplete statuses are rejected on resume instead of silently retried. A missing reply preserves unknown physical evaluator work as unknown, not zero.

Each existing cell must match its exact cell specification, plan, binding, source, native binary and model. Write-once receipts are not overwritten. Unreceipted logs cause a stop so a failed attempt cannot silently disappear. The final close-failure correction applies before a receipt is persisted and also when a scored receipt is validated.

`actual_game_processes_started` counts receipts with native operations; `actual_game_coverage_complete` concerns starts, not 76 successfully scored games. Reports must continue to display unscored/failure counts and cannot translate that coverage flag into completed strength evidence. No final result claim is made by this review.

## Release boundary

`run()` checks RELEASE before prepare/bind/replay/probes/games. It requires the explicit external/scientific release flags, exact released binary SHA and a recorded code-head ancestor. The plan and model bindings impose their own file locks. This review leaves those existing gates in place and requests no new approval step.

After the normal C06 integration gate, execute the frozen panel and preserve actual per-cell statuses. The next independent science review should examine those actual receipts, successful model fitting and native integration evidence. No additional arithmetic-only suite or real game was run during this preflight.
