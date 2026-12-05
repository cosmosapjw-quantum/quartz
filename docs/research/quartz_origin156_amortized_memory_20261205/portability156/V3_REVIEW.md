# Origin156 V3 orchestration: bounded independent review

## Disposition and scope

**No remaining concrete source blocker was found in the reviewed V3 staging and serial-operation chain after the four corrections below.** This is a source review plus three local temporary-file checks of the unchanged original mirror. It is not an actual V3 deployment, a full V3 integration run, a scientific trial, or a completed backup/publication claim. The reviewer did not modify the reviewed sources, production files, Git, or any remote process. Only local review evidence was written.

The actual V2 PLAN/no-move evidence is bound by the supplied fixed SHA values in V3. Its live bytes were not reopened by this review. Runtime `inherited_plan()` must still verify those exact receipts, journal event sequence and zero-mutation boundary. The final original mirror and full C10 restore remain mandatory.

## Reviewed identities

Paths below are relative to `origin156_build/`.

| Source | SHA256 |
|---|---|
| `storage_agent/bulk_preseed/bulk_preseed_c06_v3_156.py` | `909b056e585d9c525a72df34a9799f1bef773093247a513dfaf74fc111adab0a` |
| `native_agent/storage_portability/portable_stage156.py` | `2635e0d30e74d8b8279ae778c2cc1fbc7e9574eae74cc96004fc4365317b8b3d` |
| `run_bulk_preseed_v3_156.py` | `feaec549824a49ae0095f367a3f0bf29233bbde885cc7027cecfae8c94e733e2` |
| `resume_C06_mirror_v3_156.py` | `0a0f5173c5acdd1857ffb3a59b492c47ecde0b06e7cc962a136496f2e4367fd3` |
| `cleanup_interrupted_partial_v3_156.py` | `21ec45182673aab55bbf41ee177e9beeb72842527684df7810444039828fb1e4` |
| `finish_operations_v3_156.py` | `b0c2c13de7a27a59bb2840d79d4539f4b41769ea20c393c5b06cfb81cd726edc` |
| `theory_agent/ops_guard156/qmc_guard156.py` (finish-file/session interface only) | `b87da97cd698d01b3c4157793ae6544228ecbabd48c382e7983c2af331b44b21` |

All seven sources compiled in memory without execution. No `_PENDING` source-pin literals remained. The helper-to-portable, driver-to-helper, finish-to-driver/resume/cleanup, finish-to-helper and cleanup-to-helper SHA links were checked against the actual local bytes. The unchanged H adapter and V2 helper still matched `78dcc834...` and `fc218544...` respectively.

After the final receipt-field correction, the six V3/portable source identities and pin links were checked again; no functional tests were repeated. The source identities in the table reflect that final check.

## Findings corrected by the source owner

1. **Existing shared external CAS.** The first V3 draft required `nlink == 1` for every non-reused destination after the barrier. This would reject valid existing unindexed external objects created by the authorized parent-CAS hardlink preseed. Original V2 and H.mirror permit those existing shared inodes after full hash verification. The reviewed correction requires `nlink == 1` only for newly copied destinations. An existing fresh destination must have the expected full digest and its entire pinned `destination_stat`, including the existing link count. The helper does not describe such existing objects as new independent copies.

2. **Failure after quarantine source unlink.** Initially, `relocated_partial_source_paths` was only appended after the portable function returned. A failure after successful unlink but before its final directory barrier/return would therefore leave an empty top-level path list despite a nested `source_unlinked=True` receipt. The reviewed correction retains the portable exception receipt, separately reports the current owned-partial existence, and adds the original path to the top-level relocated list when unlink is confirmed. An unconfirmed interruption between the syscall and flag assignment remains distinguishable through the observed source state.

3. **Guardian notification for preflight failure.** Initially, pin/HEAD/STATE preflight preceded the first progress record, so a failure there could not immediately trigger the guardian's terminal-phase handling. The reviewed runner now records `checking_V3_source_and_authority_preflight` after validating the new session argument and before those checks. Subsequent failures retain that session and write `failed_preserve_all_evidence`. Invalid CLI/session input is still refused before initialization; this does not constitute a started, bound operation.

4. **External file-fsync receipt scope.** The draft's unrestricted `per_file_external_fsync=False` flag conflicted with the portable quarantine's intentionally durable file copy. The reviewed correction uses `bulk_canonical_per_file_external_fsync=False` for the bulk staging scope, and separately records `owned_partial_file_fsync_completed`. That flag starts false and becomes true only when the successful quarantine result or its failure receipt actually confirms `file_fsync_performed=True`. It does not treat a later directory-fsync failure as if the earlier file fsync had not happened.

## Canonical paths and publication boundary

`stage_direct()` opens the final destination basename with `O_CREAT | O_EXCL | O_NOFOLLOW` through an opened, identity-checked parent directory. It does not rename, hardlink, truncate or overwrite an existing target. It hashes every source byte copied, verifies source identity before/open/after, verifies the newly created independent destination, and deliberately defers durability and destination readback to V3's global barrier. A failure preserves any created prefix and emits a portable failure receipt; it does not remove or retry the destination.

A canonical object pathname is not sufficient publication authority. V3 never calls the original publication/STATE writers or mirror. Its source-pinned inherited plan excludes PUBLICATION metadata, distinguishes previously published C05 objects from absent destinations, and requires the exact C05 authority hashes to remain unchanged. After staging it performs one `syncfs`, directory barriers, full readback of all non-reused objects and metadata, and final source/destination stat checks. Only exact unchanged C05 STATE entries may use stat reuse. The source and destination verification partitions remain explicit; uncopied HOT source bytes are deferred rather than claimed to have been fully hashed by this helper.

The unchanged H.mirror independently performs `package(HOT, full_cas=True)`, rejects changed/unindexed external size or digest mismatches, verifies metadata/bundle/remote identities, and only then advances PUB and STATE. A prefix left by failed direct staging is therefore a diagnostic artifact that blocks mirror until separately resolved. The V3 driver and serial runner stop on a nonzero result and never automatically invoke mirror after that failure.

## Portable quarantine and failure recording

The reviewed portable API matches V3's positional arguments and result consumption. The exact owned partial basename, digest, 3,242,596-byte size and saved source stat are bound before copying. A new independent quarantine destination is fully copied, file-fsynced, ancestor-directory-fsynced and fully hashed before the original path may be unlinked. The source is then reopened by parent fd, its full identity is checked again, and the durable local journal callback must complete before unlink. After unlink, an immediate event, source-parent fsync and source-absence/target-identity checks are required.

The final portable module's `PortableStageError.receipt` contains phase flags, `source_unlinked`, and observed source/destination existence and stat information. V3 preserves it in failed results and performs no rollback. Newly copied quarantine data is not claimed to preserve the original inode. This is materially different from the failed V2 rename and is recorded as an independent copy with an authorized source-path relocation.

## Serial chain and cleanup

The driver is run synchronously, its exit status and receipt hash are checked, and evidence is copied to RUN before the unchanged original C06 mirror is resumed. C07-C10 publication follows only a successful mirror. The runner exposes `final_head` at the C10 phase before starting full external restore. Each cleanup remains sequenced after the successful restore receipt, and child failures stop all subsequent actions. No previous V1/V2 helper, failed finish file, failed log or failed receipt bytes are overwritten. The older interrupted C06 checkpoint log/dispatch are moved to fresh `attempt02` names before their original pathnames are recreated for the mirror attempt.

The new partial-cleanup source differs from its prior V2 version in exactly four authority literals: dispatch filename, audit namespace, success status and helper SHA. Its BEFORE-receipt, unlink, directory-fsync, AFTER-receipt and failure handling code, from `before = None` through the final main call, is byte-identical. That block has SHA256 `bd9982f94737343c52f9cf7c48895bbbc96f5d6c4e2ef03a438e870122b6b20a`. No deletion logic was independently broadened by this review.

The guardian interface reads the new V3 progress filename, requires the matching session and a fresh timestamp, and reacts to the same failed/completed phase names emitted by the runner. This review checks that interface only; it neither authorizes nor exercises process signals.

## Focused local verification and limits

`V3_PUBLICATION_BOUNDARY_CHECK156.json` records three completed checks using the real unchanged H.mirror and local temporary files. Deployment paths and Git verification were mocked; no actual backup or repository was opened:

| Case | Observed outcome |
|---|---|
| Short object prefix at its canonical digest pathname | `existing external CAS size mismatch`; PUB/STATE and failed bytes remained unchanged. |
| Full expected size but incorrect bytes at canonical pathname | `changed/unindexed external CAS SHA mismatch`; PUB/STATE and failed bytes remained unchanged. |
| Correct existing unindexed external object with `nlink=2` | Mirror performed full hash verification and accepted it while preserving the shared inode/link count. |

These checks directly cover the new canonical-path concern and the corrected existing-hardlink boundary. They do not establish V3 runtime completion or power-failure behavior. The native portable module's separate focused tests are author evidence and were not rerun as part of this review. No new scientific runs or performance claims were made.
