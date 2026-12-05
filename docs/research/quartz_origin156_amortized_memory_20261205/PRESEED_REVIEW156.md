# Origin156 external CAS preseed: independent review

Review date: 2026-12-05, Asia/Seoul. Reviewer: `/root/literature156`. Scope: local source, preserved local provenance, and temporary filesystem tests only. No remote process, NAS path, scientific RUN, Git mutation or actual helper execution was accessed or performed.

## Decision

**Code-review gate: pass for corrected helper `1a79c55a…3ec42c`; no remaining blocking code defect in the reviewed scope. Actual runtime execution remains unverified.** The original helper was blocked by one local verification defect, F1 below. Root authorized the implementation owner to add a final selected-CAS snapshot check. The corrected diff is limited to that final check; this reviewer inspected it and independently ran all 30 temporary-filesystem tests, exit 0. The deployment/publication gates and hardlink-to-original-adapter integration are consistent with the intended optional C05-to-C06 transition. This gate does not assert that C05 has completed, that the actual mount supports hardlinks, or that preseed has run.

| Reviewed artifact | SHA-256 | Bytes |
|---|---|---:|
| Original `preseed_external_dedup156.py` | `bb77450f7536e32357bfce440a8f677fb9d0e3cbff2e339f86748d2570cf3269` | 17,799 |
| Original `test_preseed_external_dedup156.py` | `a855de86259df93dc0b67c9882c98749d52f511a8820102190a0e6ab11dff1ff` | 18,044 |
| Corrected `preseed_external_dedup156.py` | `1a79c55ae6cab14dce8cc1bbe08e0eb2b05556d7c5754e20ae2bf9bc3d3ec42c` | 18,725 |
| Corrected `test_preseed_external_dedup156.py` | `d203c551ed9ba1e8d7bd678bec205d750c8fc422d16b32e4572483a4d858f673` | 21,893 |
| Pinned `hot_backup156.py` | `78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac` | 28,916 |
| Pinned `cleanup_hot_backup156.py` | `5c45d96bc731976878da80e1be86d07523be37e9f43e1f83e750dc2e063cfa26` | 14,984 |

The original 18-method suite was independently run with `PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s origin156_build/storage_agent -p test_preseed_external_dedup156.py -v`; it reported 18 tests in 0.260 s, OK. The author’s separately preserved `TEST_DEDUP156_03.log` has SHA `d6f33075f088e465ea5986cee9fc20befe67e1a65fb35fea30e5bbf4c8e321bf` and its verification manifest records exit 0. The review then exercised the additional F1 counterexample, which was absent from that original suite.

## F1 — Medium, corrected: selected CAS could change after individual readback and still receive final success

**Location:** original `preseed()` lines 253–271, after `link_one()` returns and before `status='verified_external_dedup_only'`.

Each new link receives a full source/readback hash and checked inode transition. However, the final checks revisit RUN, current C05 authority, and parent authority/cleanup receipts; they do not compare the selected CAS objects with the stamps recorded after their individual readbacks. A newly added object is not yet part of the C05 indexed CAS set. The parent authority check deliberately does not rescan CAS.

**Actual local counterexample:** use the existing temporary `DedupTests` fixture and its original `link_one`. Immediately after that function verifies and returns its row, overwrite the selected parent source with different bytes of the same length. The hardlinked destination changes with it; current RUN remains an independent, unchanged copy. The original helper still returned:

```text
status: verified_external_dedup_only
expected SHA: 8db2e452279c963dabff18e43b9414ce1aa78831207591026ad076468b623028
actual destination SHA: 401b6d95580ca91c09f9076fb186742dfee6c2dd50aa637aa856c36f5455c8ab
recorded source_after equals current stamp: false
RUN bytes unchanged: true
```

This injects a violation of the acknowledged writer-quiescence assumption; it is not an observation of a real concurrent writer. Nevertheless, source-snapshot guards are intended to detect such violations, and the final success receipt becomes stale while the helper is still running. The original C06 mirror would subsequently hash and reject the corrupted object, so this is **not a publication bypass or automatic overwrite/deletion**. It is a concrete gap in the helper’s own successful-verification claim.

**Minimum correction:** after final RUN/current/parent checks and immediately before success, compare every completed row’s source and destination to its full verified stamps. Use `source_after`/`destination_after` for new hardlinks and the saved `source_before`/`destination_before` for verified-existing rows. Preserve the existing failure receipt, journal and already-created names on mismatch. Add same-length byte mutation, mode change and unlink counterexamples for both source and destination, including the verified-existing path. Do not modify the original adapter, common helper, source pins, STATE or publication to make a refusal pass.

**Disposition — implementation-verified:** corrected source `1a79c55a…3ec42c` adds exactly this final selected-object check after the last parent-authority check. It first requires both names still to exist, then compares complete source and destination stamps against the appropriate saved values. A mismatch flows through the existing failed-receipt/journal path; it does not emit the success-only linked-object counts or delete anything. Twelve added tests cover source/destination × same-length bytes/mode/unlink × newly linked/existing objects. The author preserved a red run with 12 failures against the original source and a green 30-method run. This reviewer independently ran the corrected 30-method suite; the exact original link-return byte-mutation counterexample is included and now fails closed. The original source and its earlier evidence remain in `history/pre_final_recheck_bb77450f7536/`.

## Current156 completion and deployment gates

The helper requires the exact ROOT/RUN/HOT/OPS/external directories, fixed research branch, unchanged adapter/cleanup/common source pins and C05 HEAD `d2cf35ba306237dbb37ad9b234882051c3071960`. The common pin remains `0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e`.

`completed_c05()` calls the original `load_state()` and `package()` validators. These verify the exact R01-to-C05 publication prefix, manifest/helper/base-bundle authorities, R10 bootstrap binding, directory identity and STATE source/ledger linkage. HOT, external and STATE publication text must agree; the last stage and HEAD must be C05. All indexed external CAS stamps must still match the completed mirror STATE. The completed C05 mirror receipt must be present locally and byte-matched externally. A publication row alone cannot satisfy this gate. `verify_remote()` checks the live branch/HEAD/tree, BASE ancestry and exact origin branch ref. These are read-only checks; the preseed helper contains no commit, push or ledger-update operation.

The before/after context equality guards rerun those checks around linking. While C05 is still waiting inside its mirror or receipt copy, this gate cannot legitimately succeed. The helper must remain unexecuted until the existing writer has finished and controlled writers are quiescent.

The `/proc` check observes same-UID command lines, cwd/exe, descriptors and mappings; it explicitly reports `complete_process_census=False`. It supplements the operator’s controlled-writer acknowledgment and is not a filesystem lock or proof against inaccessible/new processes. The handoff correctly requires the helper code, cwd and stdout/stderr to be outside RUN/HOT/OPS/external. Otherwise the process census can detect the helper itself and refuse. This is a deployment condition, not a reason to weaken the census.

## Parent155 publication, cleanup and inode metadata

`parent_final()` requires all 20 stage labels, the final published/remote HEAD equal to parent155 BASE, the pinned C10 manifest, pinned external readback and exactly one matching successful cleanup receipt. Parent HOT and OPS must both be absent, including broken-symlink names. The pinned parent manifest and readback match the preserved local `origin155_build/CLOSURE_PROGRESS155.json`:

- Manifest: `46b1b7365b9b49444e185cc1ba64837483c88422c4908ff9389ec88b26fef043`.
- Readback: `aba15663b118bb00063d74d6b11da141e037c67154ef4d68bcab1a0e6d231538`.
- Final HEAD: `33dab1ff1a06b162fdb64c5401159fb22ff58026`.

The successful cleanup must bind the same head/tree/manifest/readback, exact current publication hash, 20 stages and the two removed HOT/OPS paths. This protects a completed historical boundary; it does not rescan every parent historical manifest/CAS object. Only objects in the pinned final manifest that also match current RUN are selected, and every selected source is freshly hashed. The helper states that narrower verification scope. Unreferenced or historical-only objects are not borrowed.

Hardlink creation necessarily changes the shared inode’s `nlink` and `ctime`. It does not preserve the parent’s old archived STATE stat tuple. That change is acceptable **only after the parent’s cleanup completed**, as this helper requires. The parent cleanup code compares external stamps with its then-current STATE before deleting independent HOT/OPS; calling it again using the old archived STATE after new links would not represent the original cleanup. The completed cleanup receipt remains an observation about its past execution, not a perpetual metadata invariant.

`link_one()` preserves device/inode, byte count, mode and mtime, requires `nlink` to increase by exactly one, records both before/after stamps and independently hashes the new name. Parent names are retained. Parent restore155 verifies SHA/size, copies CAS bytes into new regular files and applies restored-file modes there; it does not require the external object’s original `ctime` or link count. Thus a legitimate link-count transition does not invalidate the parent’s byte-based restoration contract or change Git/manifests. The local source review did not re-run an actual parent restore.

## No overwrite/deletion and partial preservation

The only CAS mutation is `os.link(..., follow_symlinks=False)` to an absent name. Existing destinations are fully hashed and retained. `EEXIST`, `EXDEV`, unsupported linking, source replacement, changed stamps, symlinks, nonregular files, size/hash conflicts and selected `.partial` siblings cause refusal; no fallback overwrites or deletes them. The helper contains no CAS unlink/chmod/truncate/copy branch. Its own journal/result files use exclusive create.

All proposed source/destination matches are preflighted before the first link. New link intents and verified results are appended to a local journal and file-fsynced. A later failure preserves parent history and already-created links; it records an explicit failed status rather than rolling them back. Directory fsync is explicitly not performed, so neither the helper nor this review claims crash-durable publication. A link may fail or disappear before a later mirror; the normal adapter must then copy/verify it through its existing path.

The two external names share a failure domain. An in-place mutation through either name affects both; they are not independent backups and earn no extra backup-safety claim. Controlled immutability, the final snapshot guard, subsequent mirror verification and independent HOT are the applicable boundaries.

## Original adapter and final cleanup compatibility

The existing `mirror()` permits valid additional external objects. For an existing digest absent from `STATE.external_cas_stats`, it executes a full SHA read and records it as `freshly_rehashed_existing_CAS`; it does not treat an unindexed preseed as stat-only reuse. It then rechecks the verified stamps before publication. The new helper never inserts a preseed into STATE itself.

The unchanged `checkpoint()` first runs `preseed_run()`, which copies RUN bytes into separate HOT regular files. `package(HOT, full_cas=True)` requires correct digest/size and `nlink == 1`; HOT must be on the other device. The local integration test used actual temporary hardlinks, retained an independent HOT inode, then ran the original C06 mirror with mocked Git/device/process boundaries. The preseeded digest was fully rehashed, not copied, and only the original adapter advanced STATE.

Current156 final cleanup still requires its full external C10 restore/readback and unchanged external stamps from the completed mirror. Removing independent HOT/OPS does not unlink the parent external CAS name. Parent/source nlink changes are established before the first current mirror stat is captured; no helper rerun after C06 is permitted by its C05 gate. The helper does not replace, weaken or execute the final restore/cleanup contract.

## Evidence boundary and next owner

The local suite uses real file hashes, filesystem links, inode metadata and failure preservation. Physical mount separation, deployment paths, remote Git and process census are mocked. No result establishes actual mount hardlink support, measured I/O speedup, completed C05 mirror, actual dedup completion or successful C06/C10 publication.

Final independent test receipt: `PRESEED_REVIEW_TEST156.json`. It records corrected source/test identities, 30 methods, exit 0 and reported test time 0.552 s. Raw log: `PRESEED_REVIEW_TEST156.log`, SHA `09258b2f29cae91735d745427023ebee26351bbedf3fd1910f1b1c84771edcc8`. The author’s preserved red log SHA is `dc68394ca9ab2cb2b39e013bc110b0549eb070ab6edf3b5bb8ef55dd7468878d`; its green log SHA is `7e5fc30f148f85b02b6a869d119cce1479963b3d943f29db70d74ec798b6a61d`.

Implementation owner `/root/learning156` completed F1; the reviewer changed no helper, adapter, test, pin, ledger or STATE source. **Next owner: root**, for deployment only after C05 completion, controlled-writer quiescence and every runtime gate have been established. The reviewed helper remains optional. A runtime refusal requires preserving its evidence and understanding the cause; this code-review pass does not authorize changing pins, bypassing gates or calling a partially completed C05 mirror successful.
