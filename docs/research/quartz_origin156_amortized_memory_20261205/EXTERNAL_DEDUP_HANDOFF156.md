# Optional external CAS preseed — source-only handoff

## Decision and implementation boundary

The pinned `hot_backup156.py` permits additional valid objects in external CAS. `mirror()` reads every previously unknown existing digest in full before adding its current stat to STATE; `package(EXTERNAL)` does not impose `nlink == 1`. Independence is required for HOT. The new `preseed_external_dedup156.py` therefore adds optional same-device hardlinks before C06 without changing the adapter, common, publication ledger, or STATE.

The new helper and its tests exist only in the local build. No actual external CAS, remote process, scientific RUN, Git state, or NAS was modified by this task. The final30 tests exercise real temporary files and real hardlinks. Actual mounted-device separation, deployment paths, remote Git calls and writer census are mocked in integrated fixtures. These tests establish neither NTFS support nor reduced elapsed time on the real device.

## Conditions before the first link

- Exact156 ROOT, branch, RUN/HOT/OPS/external paths, pinned adapter/common and the reused process-census helper are checked. The current live and origin HEAD must be the published C05 commit `d2cf35ba306237dbb37ad9b234882051c3071960` with its exact tree, and parent ancestry must hold.
- External ledger, HOT ledger and completed STATE must all be C05 and byte agree. The C05 mirror completion receipt must exist locally and match its external copy byte for byte. The indexed external CAS stats must still match STATE. A publication row by itself is insufficient.
- Parent155 final manifest is pinned to `46b1b7365b9b49444e185cc1ba64837483c88422c4908ff9389ec88b26fef043`; its complete20-stage ledger, final HEAD `33dab1ff1a06b162fdb64c5401159fb22ff58026`, pinned external READBACK-C10 and successful cleanup receipt must agree. Parent HOT/OPS must be absent. This avoids invalidating a still-pending parent cleanup's recorded `ctime`/`nlink` conditions.
- Both fixed external CAS directories must be real directories on the same device. Current RUN and HOT must be on the other device. Explicit controlled-writer quiescence is required, supplemented by the existing same-UID `/proc` census. That census is recorded as incomplete; inaccessible processes cannot be certified absent.
- Current RUN gets a full regular-file SHA inventory. Directory exclusions match checkpoint (`target`, `__pycache__`, `.git`). This optional helper rejects eligible RUN symlinks, special files and `.partial` files even though the main checkpoint can support source symlinks.
- Only the intersection of current RUN digests and the pinned final155 manifest is eligible. Historical-only or unreferenced parent CAS is excluded. Full source hash, declared size and regular-file identity are checked. An existing destination is verified and preserved; conflicts or a selected source/destination `.partial` cause refusal before linking.

## Link semantics and provenance

`os.link(..., follow_symlinks=False)` is the only CAS mutation. It has no copy, overwrite, unlink or fallback path. Each absent destination receives full SHA/size readback; its device/inode, mode and mtime must match the source, with `nlink` exactly one larger. Parent file names and contents remain in place. Parent `ctime`/`nlink` changes are explicitly recorded. The parent's archived cleanup receipt remains a historical observation, not a claim that those metadata are unchanged today.

New external names share one inode. They are **not independent backups**, and no extra safety credit follows from the link count. The original adapter still independently copies RUN into HOT before C06. At C06 mirror the previously unknown external object is fully rehashed and added to STATE by the original adapter. The helper never inserts it into STATE itself.

An append-only local OPS journal records preflight, every link intent and each successful readback. A separate result records identities, source manifest/RUN references, source and destination stamps, failures, actual wall/process CPU durations, and unchanged-ledger claims. Failure preserves both original history and any already-created names; no rollback deletion is attempted. A failed readback leaves a conflict for explicit review rather than silently publishing it.

After the final RUN, C05 context and parent-authority checks, every completed source/destination is checked again immediately before success. Newly linked rows must match their recorded post-link stamps; existing rows must match their verified preflight stamps. This detects subsequent byte, mode, inode/link-count or path-existence changes, including changes to new objects absent from C05 STATE. It records a failed receipt if this check fails. It supplements explicit writer quiescence; it is not a filesystem lock or a promise that another writer cannot change bytes after return.

Directory fsync is deliberately not claimed. The receipt certifies observed namespace and full-byte readback, not crash-durable publication. A disappeared preseed link can be copied by the normal mirror. All C06 publication and final restore obligations remain with that adapter.

## Intended later sequence

1. Let the existing C05 mirror finish completely, including externally copied completion receipt and STATE. Do not run this helper beside that writer.
2. Finish scientific writers, preserve the current independent local archive, and keep live/origin HEAD at C05. Run helper code from outside RUN/HOT/OPS/external, with stdout/stderr also outside those roots. Its reviewed `hot_backup156.py` and `cleanup_hot_backup156.py` imports must be available alongside it; `python -B` avoids bytecode files.
3. Run `python -B preseed_external_dedup156.py --execute --quiescent` once. There are no arbitrary path overrides. Preserve the resulting OPS receipt/journal and any refused partial/conflicting paths. Unsupported hardlinks or a failed runtime gate are a concrete blocker; do not alter pins or delete evidence to force it through.
4. Continue the original serialized `checkpoint C06` workflow. Verify that the original mirror reports these objects under `freshly_rehashed_existing_CAS`, and then continue normal stage publication, backup and final restore. The helper is optional; if it refuses, use the original adapter's normal copy path once the cause is understood.

## Verification and evidence

The focused suite covers parent-manifest and cleanup gates; full-C05 STATE/receipt/HEAD gates; physical-device and fixed-path refusal; stale source, size/hash corruption, symlink/special file and `.partial` refusal; destination race and `EXDEV` without fallback; post-link readback failure retaining both names; frozen-RUN changes producing an explicit failed receipt; and original C06 mirror integration. In that integration, a real external hardlink is freshly rehashed while the HOT object remains a different inode with `nlink=1`.

The first raw test log is retained. Five initial integrated tests refused fixture HOT/external ledgers because separately generated BASE metadata contained different path bytes. The fixture was corrected to copy metadata bytes with independent ordinary file copies, matching the actual prepare behavior. Production refusal behavior was not weakened. The final test receipt and exact source identities are in `EXTERNAL_DEDUP_VERIFICATION156.json`.

Independent review then reproduced a stale-success defect in the earlier helper `bb77450f7536e32357bfce440a8f677fb9d0e3cbff2e339f86748d2570cf3269`: after `link_one` readback, a same-size write to the shared source was invisible to the remaining metadata checks. That version, its18-test handoff and verification JSON remain byte-preserved under `history/pre_final_recheck_bb77450f7536/`. Twelve new tests cover source/destination × byte/mode/unlink changes for both new-link and existing-object branches. `TEST_DEDUP156_04_RED.log` records all12 refusing assertions failing on the old source; the final stat recheck makes all30 tests pass. The code fix changes only this success boundary; all immutable adapter/common pins remain unchanged.
