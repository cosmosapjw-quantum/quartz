# Supplemental readiness archive cleanup: independent bounded review

**Final scoped verdict: the identified directory-durability blocker is resolved in source `6ec341bca1817deb65cfc06254c872f1428a65020e35b8f7d25654e74d13bdc1`. No remaining concrete blocker was found within this bounded review. This is source/temporary-fixture verification, not authorization to skip the actual final external C10 guards.**

## Scope and identity

Reviewer: native156. Review covers only `cleanup_readiness_archive156.py` and the existing temporary-file tests, with direct reads of the called `hot_backup156.py` and `cleanup_hot_backup156.py` functions. No remote execution, production deletion, frozen-source change, Git/NAS mutation or actual C10 restore is performed by this review.

Initial reviewed cleanup source SHA256: `d0547c61de0d29d115f185a801469e6b41b5267c5280170177fa26e09bf373ef`.

Initial test source SHA256: `8048962e8c190f781c108a938707ff57fbae155e52da8a14717f89512f9b1c31`.

Pinned dependency identities were read and confirmed locally:

| Source | SHA256 |
| --- | --- |
| hot_backup156.py | `78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac` |
| cleanup_hot_backup156.py | `5c45d96bc731976878da80e1be86d07523be37e9f43e1f83e750dc2e063cfa26` |
| fixtures156.py | `b33f66fdd942a464f424d2c0cbaf421ad0cfb7be83eb07a1c7e27c9a99e04f54` |

The only deletion target is the fixed supplemental `C06_READINESS156.tar.gz`, 596,493,846 bytes, SHA256 `ef6ca9af59e7c81372298245de254233b23a0a10196243592f2f2ebfb423ce5a`. The requested contract preserves all original member bytes and original member modes through the committed projection and external CAS; it does not preserve byte identity of the compressed container after deletion.

## Initial verdict

**One concrete durability blocker on the initial source; ordinary scope and exception handling checks passed.** Root accepted this blocker and authorized a helper-only correction. The corrected source and focused independent verification are recorded separately below; this initial finding is retained without rewriting its evidence.

`create_json` fsyncs the receipt file, and `H.copy_verified` fsyncs and hashes its temporary copy before renaming. Neither path fsyncs the receipt parent directory. Both audit tag directories and possibly their base directories are created in this cleanup. The initial implementation reaches `os.unlink(ARCHIVE.name, dir_fd=fd)` without any directory fsync, then fsyncs the archive parent. Thus it does not establish the intended receipt-directory durability boundary before making archive deletion durable. The comment describing a durable local FAILURE receipt has the same missing parent-directory synchronization.

This is a power/host/filesystem-crash durability gap. A normal Python exception alone does not imply lost directory entries, and this review did not simulate a power failure or demonstrate actual data loss. The direct observation is the exact ordering of real fsync/unlink calls in the temporary fixture.

Minimal required correction: keep H/C/common bytes unchanged; synchronize local receipt creation and external receipt rename, including newly created tag/base ancestry up to the existing OPS/external directory, before returning the BEFORE receipt pair and reaching the unlink. Treat unsupported/failing directory fsync before that boundary as a blocked cleanup with the archive retained. Synchronize local AFTER/FAILURE receipt directory entries as well. No wider storage redesign is requested.

## Verified behavior outside that blocker

- Fixed-source checks bind the paths/ref, reviewed backup adapter, readback checker and common helper. `H.need` guards remain effective under Python optimization.
- `C.check_readback` requires all 20 published stages through C10, exact commit/tree/manifest/bundle/publication identities, full current and historical CAS counts and bytes, complete restored file/mode counts, and successful native/external restore probes. The additional post-probe file count is checked.
- Projection and snapshot must equal their committed bytes at the published final head. Their linkage and the pinned archive path/SHA/size are verified. All 10,184 snapshot members must be mapped, and each exact member digest/size/original mode is checked against that snapshot.
- `carrier_mode` and `original_mode` intentionally differ. Original modes are preserved per member in the committed projection; the carrier metadata records the actual restore mode. Shared byte-identical carriers can safely represent members with different original modes.
- Every distinct relevant external carrier CAS object is freshly hashed and size-checked. A stat-based recheck catches changes after the fresh hash. Source/authority identities and the archive are checked again before the deletion boundary.
- The sole deletion site is the basename unlink within a verified, no-follow directory descriptor. There is no recursive deletion, path parameter or code path deleting the original RUN, its receipts, projection, snapshot, unrelated archive or external CAS.
- BEFORE copy failure retains the archive. An external AFTER copy failure preserves a local record of the actual completed deletion and does not invent rollback. The existing tests directly exercise both paths.

## Independent local evidence

`check_cleanup_durability156.py` performs one bounded local run pinned to the initial source. `INDEPENDENT_CLEANUP_CHECKS156.json` and `.log` preserve the actual result:

- Existing suite: **15 run, 15 passed, 0 failures, 0 errors**.
- Independent edge check: **1 actual temporary cleanup** instrumented at fsync/unlink calls.
- Directory fsync calls before archive unlink: **0**.
- Both BEFORE receipt parent directories absent from that pre-unlink fsync set.
- Real test archive deleted; unrelated fixture files and ordinary success behavior remain covered by the original suite.
- Production remote calls: 0. Production files modified: 0.

Git/publication execution, actual independent-device placement, fixed deployment roots and quiescence are mocked in the fixture. The actual open-file-reader observation test uses the local process interface, but does not constitute a complete process census. The code itself explicitly records that process census limitation and depends on the requested controlled-writer quiescence.

## Operational limits

Passing this local review cannot establish that external C10 has actually completed, that the production filesystem supports directory fsync, or that the live archive may now be deleted. The executable must pass its actual C10/Git/readback/CAS/source guards on the real storage after root-controlled writers exit. Any failure before the unlink must leave this supplemental archive in place. No additional scientific evidence or performance credit follows from this cleanup.

## Final correction review

Final cleanup source SHA256: `6ec341bca1817deb65cfc06254c872f1428a65020e35b8f7d25654e74d13bdc1`. Final test source SHA256: `ffa842cfb3899021306b68e2c111da7b2b8fffe57ad0b48de5f23d014c4f3464`. The exact initial-to-corrected diff is `INDEPENDENT_CLEANUP_FINAL_DIFF156.patch`, SHA256 `5c3d9c534f850bbed77e91ae957181114c4676a9efe17376c94d8fd0ba458a4e`. The pinned H/C dependency hashes above remain unchanged.

The diff is confined to directory synchronization: `fsync_directory` checks real-directory identity around a no-follow open and actual fsync; `fsync_ancestry` bounds traversal to the declared root; `create_json` synchronizes its parent; successful receipt-pair completion synchronizes both tag/base/root ancestries after the verified external rename; local failure receipt handling also synchronizes its ancestry. No deletion target, member mapping, C10 authority, CAS verification or source pin was changed.

An independent focused run of the four new tests completed with **4 passed, 0 failures, 0 errors**. It verified actual descriptor-based directory synchronization for all six required local/external ancestry directories before the sole unlink, local receipt parent synchronization before external copying, and archive preservation when either local or external directory fsync raises unsupported-operation errors. The final source SHA was checked before and after that run. Evidence is in `INDEPENDENT_CLEANUP_FINAL_CHECKS156.json` and `.log`.

The original 15-test run and syscall-order reproduction remain unchanged in `INDEPENDENT_CLEANUP_CHECKS156.json`, `.log` and the original pinned reproduction script. The corrected source has not been represented as having passed that original red reproduction. The implementation author's full 19-test result is separately preserved in `TEST_ARCHIVE_CLEANUP156_05_GREEN.log`; the final independent run was limited to the four relevant boundary tests.

If the actual filesystem refuses directory synchronization before the unlink, this source retains the archive and raises the error. Failure of the local filesystem itself can also prevent a durable local failure record; the code does not claim to recover from an unavailable filesystem. No actual host crash, external C10 restore or production archive deletion was performed during this review.
