# Supplemental readiness archive cleanup

## Scope and current status

`cleanup_readiness_archive156.py` is a separate optional helper. It has one deletion site, `os.unlink(ARCHIVE.name, dir_fd=fd)`, for exactly:

`/home/cosmosapjw/quantum/research/quartz_origin156_operations_20261205/readiness_snapshot/C06_READINESS156.tar.gz`

The pinned SHA-256 is `ef6ca9af59e7c81372298245de254233b23a0a10196243592f2f2ebfb423ce5a`, size596493846 bytes, member count10184. It deletes no research RUN file, source, prior receipt, unrelated archive, directory, or external CAS object. The existing storage adapter, restore checker and common156 remain byte-identical. This task performed only local source work and temporary fixture tests; actual C10 cleanup remains pending root execution after final restore and review.

## Required evidence

1. Pinned adapter/checker/common sources, exact real fixed directories, and independent mainOPS/external devices.
2. The complete20-stage external publication, C10 manifest/bundle/helper identities validated by `hot_backup156.package`, and `READBACK-C10.json` accepted by the unchanged strong `cleanup_hot_backup156.check_readback`. This covers exact head/tree/publication, historical manifests and full CAS counts/bytes, restored path/mode counts and successful native/external probes. The helper additionally requires `post_probe_all_restored_files_verified == data_files`.
3. Exact current Git branch/HEAD/tree, parent ancestry and origin ref via the existing read-only `verify_remote` routine.
4. Both `D/READINESS_PROJECTION156.json` and `D/C06_READINESS_SNAPSHOT156.json` must byte-match `git show <final-head>:<path>`, including whitespace. The projection must reference the snapshot's exact SHA and the pinned archive; all10184 member keys must match the snapshot.
5. Every member must map to the actual materializer route: `run/x` to RUN carrier `x`; `sources/*` and `native/*` to `verification156/readiness_snapshot/objects/<digest>`. Digest, bytes and original mode must match the snapshot. Every carrier must be present with the same digest/bytes and valid actual mode/type in the final C10 manifest.
6. Every distinct mapped external CAS object is freshly read and hashed, beyond the prior full C10 restore coverage. The current archive receives a full hash/size check. Following durable BEFORE receipts, all verified CAS/archive stats and projection/snapshot/readback identities are rechecked immediately before the sole unlink.

`original_mode` and `carrier_mode` are deliberately different quantities. Original member modes remain in the committed projection/snapshot. The final manifest supplies the actual restored carrier mode, often0444 for stored source bytes. Equal content may serve multiple original members with different original modes. The fixture explicitly tests this case. Removing the compressed container preserves reconstructable original member bytes/modes, not the original gzip/tar container byte identity.

## Receipt sequence and failures

Audit files are outside HOT and HOTOPS:

- Local: mainOPS `/readiness_archive_cleanup156/C10-<time>/`
- External: backup `/supplemental_readiness_cleanup156/C10-<time>/`

The helper writes and fsyncs local `BEFORE_DELETE.json`, fsyncs its parent directory, independently copies it externally, and performs full destination readback. It then fsyncs both receipt directory chains: each audit tag, its newly created base, and the existing mainOPS/external root. Only after all these operations succeed can the BEFORE receipt authorize unlink. This includes the external copy's final rename and the new directory entries. A successful unlink is followed by archive-parent directory fsync, then local and external `AFTER_DELETE.json` with the same file/namespace durability sequence. AFTER references the verified BEFORE identity rather than duplicating the full carrier inventory.

Any failure before unlink preserves the archive. Unsupported directory fsync is not suppressed: it fails closed before deletion. A failure during external AFTER copy occurs after deletion and cannot truthfully be reported as archive retention; the local AFTER and `FAILURE.json` record that boundary, with file/parent/ancestry sync required for their durability claims. The already-verified external BEFORE and final C10 CAS/projection remain available. The helper performs no rollback or additional deletion. A failed external copy may leave its own `.partial`, which is preserved.

Explicit controlled-writer quiescence is supplemented by the existing same-UID `/proc` census for archive/external users. The census remains an incomplete observation; the helper does not claim a filesystem lock or certify inaccessible processes. Execute only after restore and storage writers have exited.

## Later execution

Keep this helper in `storage_agent/archive_cleanup/` with the reviewed `hot_backup156.py` and `cleanup_hot_backup156.py` in its parent directory, or preserve that import layout when staging it. Execute with Python `-B` after the final external C10 restore, with stdout/stderr outside the external backup and the archive itself:

```bash
python -B cleanup_readiness_archive156.py --execute --quiescent
```

There are no arbitrary archive/path overrides. C10 cleanup may run before or after HOT cleanup; it does not read or modify HOT/OPS STATE. If a receipt-copy failure occurs after deletion, retain the local receipts and report the observed partial receipt delivery; do not rerun deletion blindly.

## Local verification

The final focused suite has19 methods and uses real temporary tar bytes, real CAS/receipt copies, modes, file hashes and actual unlink. Deployment paths, distinct mounted devices, `git show` and read-only Git/ref checks are mocked; no live Git, remote storage or NAS operation was performed. It covers exact deletion scope, compressed-archive pinning, member/alias/mode coverage, full current CAS hashes, post-restore count/probe gates, committed byte equality, stale evidence after BEFORE copies, pre-/post-unlink receipt delivery failures, and an actual open-file census observation. Instrumented real file descriptors verify that all six required receipt-chain directories are synced before the sole unlink, and that the local parent is synced before copy. Injected local/external directory-fsync failures retain the archive.

The initial raw log is retained. Its15 setup errors came from trying to rewrite a second alias of a fixture carrier already chmod0444. The fixture now reuses an existing carrier, matching materializer behavior. Production source was unchanged for that correction. `ARCHIVE_CLEANUP_VERIFICATION156.json` records the final command, hashes and measured fixture elapsed/CPU values; these are not actual storage performance evidence.

Independent review found that the initial `d0547c61de0d29d115f185a801469e6b41b5267c5280170177fa26e09bf373ef` implementation lacked receipt-directory fsync before unlink. File fsync/readback alone did not establish the claimed crash ordering. That source and its15-test handoff/verification remain byte-preserved in `history/pre_directory_fsync_d0547c61de0d/`. The independent original reproduction is retained separately. `TEST_ARCHIVE_CLEANUP156_04_RED.log` records four added failures on that source; `TEST_ARCHIVE_CLEANUP156_05_GREEN.log` records all19 passing after the bounded directory-fsync fix. Pinned H/C/common were unchanged.

The final independent review accepted source `6ec341bca1817deb65cfc06254c872f1428a65020e35b8f7d25654e74d13bdc1` with no remaining concrete blocker within its bounded scope. It separately ran the four added directory-durability tests, all passing, with source identity checked before and after. See `INDEPENDENT_CLEANUP_REVIEW156.md` and `INDEPENDENT_CLEANUP_FINAL_CHECKS156.json`. The author's19-test run and reviewer's4-test run are distinct evidence, not23 unique tests or a production restore claim. Actual runtime guards remain required.
