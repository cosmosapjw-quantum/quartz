# Origin156 restore implementation handoff

Status: source-only implementation and 16 local unittest methods passed. The actual final restored native, training and engine executions have not been performed by this agent. C06 external execution is owned by root's prepare_science156.py.

## Deployment

Copy restore156.py and restore_probe156.py flat into the Origin156 research document directory. The root-owned common156.py remains byte-identical; its checkpoint routine already preserves the exact common/restore helper bytes for every stage. The worker is part of the Git tree restored from the selected bundle.

The new restore helper checks that its own SHA and the imported common156.py SHA match the selected stage's restore_tools records. A historical stage must be restored using its saved helper bytes if it predates this implementation. The immutable common SHA remains 0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e.

Final invocation, performed by root:

    python -B docs/research/quartz_origin156_amortized_memory_20261205/restore156.py C10 --backup-dir /mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups --scratch-dir EXISTING_SCRATCH

C10 always runs the actual runtime probes. Nonfinal stages perform code/data restoration by default; --runtime-probes explicitly enables runtime checks when all inputs are ready. There is no C10 success path that omits native, fit or external execution.

## Verification sequence

1. Require a unique ordered publication prefix R01..R10,C01..C10; C10 requires all20.
2. Verify every historical manifest against its publication, metadata schema, complete restore-tool bytes and common BASE identity.
3. Build the historical CAS union from declared digests and declared sizes, check consistent sizes for repeated digests, reconcile each publication's cumulative CAS count, and full-hash every unique object, including historical-only objects.
4. Verify full base bundle and selected cumulative delta byte identities, restore in an empty Git repository, verify both bundles, exact HEAD/tree and Git connectivity, and reject object alternates. Git operations are confined to the new temporary repository and local bundle paths.
5. Independently copy and full-hash every selected RUN path, restore declared modes/sizes and preserve original symlink metadata without creating symlinks.
6. Verify the immutable154 asset manifest and its copied CAS/runtime/frozen inputs. Historical absolute source strings remain metadata; no original source path is opened and no source-path mirror is created.
7. Run the copied native/fit worker in a fresh interpreter, followed by the copied external adapter with explicit restored ROOT/RUN.
8. Reconcile actual detail receipts, rehash every checkpoint RUN file after probes, verify protected source identities again, and require a clean tracked-source diff.
9. Write the strong READBACK-C10.json only with implementation_verified when every execution succeeded. A failed execution writes status=failed and preserves attempt logs/artifacts; it cannot authorize cleanup.

The final fields exactly match storage_agent/README156.md's check_readback contract: publication, head/tree, manifest/bundle/mathharness SHA; all20 historical_manifest_identities; union/current/historical-only CAS counts and bytes; restored path and mode/size counts; actual native_restore_probe.returncode0 and external_restore_probe.exit_code0.

## Native and training worker

restore_probe156.py imports the copied common156 first and binds its D/ROOT/RUN/PY values in memory before importing research156. It then points inherited learning152 globals and the Native constructor's default binary to the copied156 executable. No source text is patched. Live parent-worktree paths are not used; copied provenance and named ambient Python dependencies are explicit.

The lane-arm probe performs exactly23×9=207 successful bounded native searches. It uses the copied calibration[0] root and frozen F model for each lane, logical4 with physical128 and a generous CPU ceiling, and covers F/M/G/T/B plus four paid forced arms. It checks bound-model load semantics, causal trace clocks, gate score recomputation on the exact observed feature vector, and native/Python root-inference parity for each arm. These tests make no full timed-trajectory equivalence claim.

The binding probe uses disposable copies of model/gate bytes, modifies/removes only those copies after binding, and verifies immutable resident bytes remain usable. It checks ordinary-step trace carry, failed bind and invalid-query atomicity, successful rebind trace reset with ordinal preservation, F→D evaluator-epoch distinction, three static-gate binding scopes, CPU1ns root-minimum behavior, and terminal missing-model/missing-gate behavior across all nine arms. Original restored model/gate files remain unchanged.

The fit probe loads the restored tictactoe seed1565101 init and its16 G-teacher targets, then runs P and Q separately for48 SGD updates each through the actual research156.actual_fit wrapper. It verifies every protected correction/fallback, original-gradient archive readback and step streams, P autograd versus Q algebraic call accounting, changed serialized parameters, and native reload/inference of both newly fitted models. These are two new diagnostic fits, not restored campaign samples or new performance evidence; P/Q bitwise trajectory equality is not asserted.

The worker writes generated outputs only in its new native_restore_probe directory. The outer helper preserves these bytes under backup/restore_probe_artifacts/C10/native-ATTEMPT before temporary restoration cleanup.

## External routes and failures

The copied external156.py --restore-probe receives explicit restored ROOT/RUN and does not initialize the live research driver. It runs seven one-decision routes plus two retained MoHex prefix decisions: eight routes/nine attempted decisions. Success requires exact source/runtime identities, one legal answered decision per ordinary route, two legal MoHex decisions, zero native MCTS searches, zero games, and clean exits. MoHex nonzero exits, missing answers or any other real failure remain failed; configuration is not automatically changed.

Every external attempt, including timeouts and failed process construction, is preserved before temporary cleanup. The named ambient CPython/Torch/NumPy environment, compatible CPU ISA and ordinary OS libraries are prerequisites. This is not an OS or virtual-environment image restore.

## Local source-only evidence

    python -m unittest discover -s origin156_build/restore_agent -p test_restore156.py -v

16 methods pass, with corruption subcases. Tests exercise the actual20-manifest/CAS union logic, historical-only corruption, bad metadata/counts, symlink/path containment, all23 model/gate/fit input identities, eight-route/9-decision reconciliation, 23×9/2×48 aggregate reconciliation, and failure artifact retention.

A fresh local Python subprocess imports the actual copied common156/research156/learning152 code in a synthetic restored directory, verifies in-memory ROOT/RUN/default-binary binding before any engine/model execution, and verifies all copied source bytes remain identical. It does not import Torch or start native code. Fixture source/model/engine bytes in the remaining tests are intentionally non-executable. No Git command, remote command, native binary, actual fit or actual engine was run by this handoff.
