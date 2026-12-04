# Native154 implementation and evidence handoff

The research-only154 protocol is implemented and verified against the frozen R10 contract. The actual release binary is `quartz_origin154_cpu_memory_run_20261205/mcts_demo154`, SHA256 `9e35dfbe26a979aa7087cfe905283b52755598d2a2be7f97e9433488dd73b0fd`. This establishes native semantics and model/protocol integration, not cost improvement, learning benefit or playing strength.

## Source and behavioral change

A new `src/mcts/memory154.rs` reuses153's exact initialization, ordinary demand observer and retirement machinery. `memory153.rs` adds only the child-module declaration. `state152.rs` adds154 parsing, a separate session-owned resident store, dispatch and response fields. `memory152.rs`, ordinary search/selection/backup/expansion, game rules and the production default remain byte-identical to the frozen parent. Parent153 was checked clean after implementation.

The CPU controller receives the original pre-model-read process CPU start, retains it through reset, and polls before every serial simulation. CPU, physical and logical condition flags are all retained, with CPU-before-physical-before-logical reason precedence. Mandatory root work can exhaust the threshold before any simulation; that returns a current validated root result and `cpu_budget_root_minimum`. No hard all-in deadline is claimed. Post-stop retirement, tree drop, observer/evaluator/scratch cleanup and memory-receipt work are measured in a separate tail; outer response construction/serialization and client work remain part of the complete process/client ledger.

`cpu_gate154` requires an explicit `memory_admit` boolean. Gate-off and fresh operate on an isolated scratch store. A unit test compares every resident record, ID counter, clock, tier/use/EMA field, model/origin bytes and owned capacity before/after bypass, then demonstrates compatible recall on a later gate-on query. Current154 resident storage is separate from the153 session field. No past N/W/M2 or stale evaluator payload is imported.

Optional root scores preserve complete typed legal order, even when policy indices alias. Visited values are root-perspective f64 edge W/N with no second sign change; unvisited q is null. Native does not impute an action value. The extra fields are `root_action_scores`, `root_action_scores_perspective`, `root_action_scores_precision`, `root_action_scores_source`, `root_action_scores_unvisited_imputation`, `root_action_scores_legal_count`, and `root_action_scores_visited_count`.

## Actual validation

All four focused Cargo commands completed with exit0:7 new memory154 tests,10 existing memory153 tests,5 memory152 tests, and7 state/protocol tests. The total29 comprises the parent's21 scoped regressions plus8 new tests. Controlled-clock cases verify inherited start, zero-cost finite stopping, simultaneous conditions and quantum/overrun arithmetic. Actual native cases cover tiny CPU budgets, gate-off immutability/reuse, changed model epochs, one- and two-ply score signs, typed aliases and unvisited values, budget parsing, and terminal requests that skip absent model paths. The frozen153 binary's actual rejection of a154 arm is retained as baseline capability evidence.

The offline optimized release build completed successfully in279.55 seconds. A six-family smoke then ran actual trained153 SmallNet files for TicTacToe, Chess, Go5, Gomoku7, Connect4 and Hex5. At the same logical stop, fresh, memory, gate-off, gate-on and existing fresh153 gave identical policy, chosen move and root value in every lane. Gate-off performed zero lookups/journaling, and a subsequent gate-on recalled compatible records. The real CPU-stopped checks completed82–194 simulations before CPU exhaustion in these six probes and retained positive measured threshold overruns bounded by their last observed quantum. These values are contract probes, not a comparative benchmark.

Actual native-versus-Torch inference agreed within the declared2e-5 absolute tolerance. The largest observed policy difference was2.9802322387695312e-8 and value difference5.960464477539063e-8. Native terminal requests returned zero evaluator work without reading a nonexistent model; invalid zero budgets were rejected before model loading. Smoke exit0, wall1.19 seconds.

## Evidence and limitations

`NATIVE154_IMPLEMENTATION.json` binds source hashes, copied binary, all raw logs, build/toolchain receipts, protected-source checks and the actual smoke SHA. `NATIVE154_SMOKE.json` records each lane, actual model identity, inference discrepancies, CPU-stop receipt and completed process lifecycle. Full logs and baseline red evidence live under the154 run's `native154/` directory. Completed files were exposed atomically; active logs used pending paths or `.partial` files.

Toolchain: Rust/cargo1.99.0, Python3.12.13. The repository Cargo configuration compiles with `target-cpu=native`; this binary is verified on the current host and is not asserted portable to arbitrary CPU instruction sets. The exact Cargo configuration contents/hash, explicit target directory, build commands and compiler version are recorded. No scientific teacher collection, model training or game-strength campaign was run by this native implementation task. Root owns the subsequent phase release, experiments, stage checkpoints and publication.

## Publication-format repair and rebuilt byte identity

The C05 publication preflight found one trailing blank line in the new, previously untracked `memory154.rs`. The initial tracked-only diff check had not covered that file. Exactly one final LF byte was removed; every prior source byte is preserved under the run's `native154/source_snapshots/pre_eof_ba42740e/`, together with the pre-repair manifest/report/smoke and an unchanged old-binary copy. This is a publication-format failure, not a mathematical or native semantic failure.

The normalized source SHA256 is `3f9876e7a04b884be31629117a9bdb057ed0ce355ffbb46188c8ec87ea2fab7f`. An actual fresh offline release build completed exit0 in280.10 seconds and wrote `mcts_demo154.rebuilt`. Its SHA256 is exactly the original `9e35dfbe26a979aa7087cfe905283b52755598d2a2be7f97e9433488dd73b0fd`; the canonical binary was not overwritten. Existing panel/calibration/smoke binary identities therefore remain valid. The unit suite was not repeated for this single EOF-format change; the actual rebuild and byte equality are recorded in `native154/build_receipt154_eof.json`, and the current implementation manifest binds the normalized source to those bytes.

An explicit new-file whitespace check produced no diagnostics. Its no-index status1 denotes a new-file difference; the parent performs the final cached check after refreshing the index. No commit or push was performed by this task.
