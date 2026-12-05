# Fixed C06 unpublished bulk preseed

## Scope

`bulk_preseed_c06_156.py` is an optional staging helper for exactly the interrupted C06 checkpoint. It does not call `H.mirror`, change STATE/publication, overwrite a destination, remove old backups or delete any file. Original `hot_backup156.py`, `cleanup_hot_backup156.py` and common156 bytes remain unchanged. Root has dispatched the reviewed helper once; no completion or actual performance conclusion is claimed by this local handoff.

Fixed C06 head: `3efec7673ddd1237363584f4b7b2a3d3f72d61bd`; tree: `d2b26e6b83a63fa65179042ff8e1c769a5d4472c`; manifest SHA: `c2bf7591c85f96f86845d16548589c77b4b43c59ee1b153b0563d568f7a233cc`; data paths29460, unique historical CAS19089. External publication and STATE must remain C05, while HOT is exactly the C06 ledger extension. Current branch/HEAD/tree/origin and source pins are verified before and after staging.

## Actual interruption authority

The helper consumes the existing fixed mainOPS receipts without replacing their schemas or fabricating uncaptured process-generation fields:

- `C06_MIRROR_INTERRUPT156.json`, schema `origin156_owned_storage_interrupt/v1`, SHA `788a320e0e6cf3de5852612c3c2dcc1b3fe7b137fff272e66151c1797f52110e`.
- `C06_POST_INTERRUPT_PARTIALS156.json`, schema `origin156_post_interrupt_partial_inventory/v1`, SHA `5719d4f8e01865318139883d2d3800f677ccafd5aad4fcd66244d1651f735a74`.

The controlled waiter and mirror owner must be absent. Because startticks were not captured, any present recorded PID—including possible PID reuse—refuses operation. Owned script bytes must still match their recorded SHA. The existing same-UID process census supplements explicit controlled-writer quiescence.

Only the exact recorded partial can move: `objects/dbcdf32735aa9979beeee5a881dbcda8ca7c74635ea2ee2b01e69518df196811.partial`, size3242596, SHA matching that basename. Fresh path/device/inode/size/mtime/ctime/content must match the post-interrupt inventory, with both the partial and corresponding HOT source identified in the interrupted owner's recorded open files. This particular partial is recorded and verified as complete HOT bytes.

## One fixed execution

1. Read and verify package metadata and the pinned C05/C06/owned-input boundary. Build one explicit plan. Every declared unique HOT CAS and planned metadata source receives a full SHA with stable source stat; HOT files require `nlink=1` and the independent HOT device. This is the full source CAS verification pass; `H.package(full_cas=False)` supplies metadata validation without redundantly hashing all source CAS twice.
2. Verify all existing destinations fully. The active external namespace's `.partial` set must exactly equal the owned inventory. Preserved `hot_operations156`, prior quarantine and supplemental-cleanup namespaces are excluded from active partial scanning. Unknown active partials, symlinks or conflicts refuse before mutation.
3. No-replace rename the owned partial into `EXTERNAL/bulk_preseed156_quarantine/C06-<time>/<original-relative-path>`. Preserve its inode and bytes. Rename-induced ctime changes are accepted and recorded in a separate destination stamp. No evidence is deleted; the quarantine address is present in PLAN/JOURNAL/RESULT.
4. Copy each missing unique CAS or metadata file except PUBLICATION using exclusive `.partial` creation, streaming hash and source before/opened/after identity checks. Close it, then `renameat2(RENAME_NOREPLACE)` to its final staging name. No per-file external fsync is issued. Any unsupported no-replace rename fails with existing evidence retained.
5. Perform exactly one checked `syncfs` call on the external volume, then fsync all touched destination/quarantine/source-parent directory ancestries through the external root. Errors, including unsupported barriers, stop without advancing authority.
6. Fully hash every planned destination after the barriers; verify quarantined bytes/stats, recheck authority, and compare final source/destination/quarantine stats. Return `unpublished_staging_barrier_and_readback_verified` only if all pass.

The append-only journal, immutable PLAN and RESULT live under mainOPS `/bulk_preseed156/C06-<time>/`, outside protected HOTOPS. Their writes/fsyncs use the independent local device. Failure preserves every completed destination, new partial and quarantined object; it never silently retries, discards evidence or invokes mirror.

## Original final authority remains

After a successful staging RESULT and process exit, root may run unchanged `H.mirror('C06')`. Every previously unknown existing CAS is then rehashed by that original code; all metadata is fully compared. Its authority/bundle/remote/stat checks, external publication, completion receipt and STATE update remain unchanged. A failed staging RESULT is not permission to bypass its failed barrier/readback condition. This helper is not a published checkpoint, independent new backup, scientific result or performance claim.

The new quarantine is retained for separate root review after successful final external C10 restore. This helper has no cleanup operation for it.

## Tests, review and packaging

The author's focused13 methods and native156's separate13-method independent run both passed. They are the same13 unique tests, not26 independent scenarios. Real temporary files exercise exclusive writes, actual `renameat2` refusal, directory fsync, byte readbacks, exact input pins and original `H.mirror` integration. `syncfs`, mounted-device separation, census and Git boundaries are mocked; actual external barrier/runtime success is not inferred from those tests.

Coverage includes single-barrier order and zero per-file external fsync, no-replace conflict, unknown/changed partial refusal, barrier/directory/readback failures preserving C05 STATE/PUB and existing files, post-readback source/destination changes, and unchanged mirror rehash of staged CAS/metadata. Review found no remaining concrete blocker within that scope.

The only remote operation by this subagent was an authorized read-only fetch of the two mainOPS input JSON files (reader PID1684150); copied local bytes matched both reported SHA values. It did not read NAS state, signal processes, alter source or execute staging. No remote calls were made after root dispatched the actual helper.

`BULK_RAW_EVIDENCE156.tar.gz` stores unmodified raw author/reviewer logs and their JSON test receipt. `BULK_RAW_EVIDENCE_INDEX156.json` lists every member's original path, byte count and SHA; the archive was fully reopened and member-byte hashes verified. For C07 publication, transfer only the explicit `publish_files` listed in `BULK_VERIFICATION156.json`. Keep unpacked `.log` files local; do not copy them into D or stage them in Git. Source/test/review documents remain plain files. Actual production PLAN/JOURNAL/RESULT are separate runtime evidence to preserve later.
