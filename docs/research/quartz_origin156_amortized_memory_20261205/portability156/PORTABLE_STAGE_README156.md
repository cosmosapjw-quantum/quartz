# Portable no-overwrite staging for the owned Origin156 recovery

## Deliverable and status

`portable_stage156.py` provides two small operations to the root-owned V3 orchestration. It does not import or change the original H module, V2 source, STATE, ledger, worktree or backup. No production invocation was made by this author. Ten focused local tests passed; actual production execution remains separate.

Source SHA256: `2635e0d30e74d8b8279ae778c2cc1fbc7e9574eae74cc96004fc4365317b8b3d`.

### API

```python
stage_direct(H, source, destination, expected_sha256, source_stat, *, emit)
quarantine_owned_partial(H, source, destination, expected_sha256, source_stat, *, emit)
```

`H` must supply the unchanged `need`, `stamp`, `stable_sha`, `CHUNK`, `HOT` and `EXTERNAL` interface. Paths are absolute. `source_stat` is the complete expected H stamp, already bound to the authorized plan/owned-interruption receipt. The root orchestration remains responsible for the exact source/plan pins, current writer quiescence, filesystem identity and its final publication gates.

`emit(kind, payload)` is mandatory and must append the JSON event to the mainOPS journal, flush it and fsync it before returning. The helper passes a deep snapshot to avoid later mutation of a recorded payload. A callback failure stops the operation. No callback may publish or re-enter the operation.

## Direct destination staging

`stage_direct` permits exactly `HOT/<relative>` to `EXTERNAL/<same relative>`. It creates the final destination with `O_CREAT|O_EXCL|O_NOFOLLOW`, so an existing or competing destination is not replaced. It checks the expected source snapshot, the opened source fd, its streaming SHA/size, its unchanged final identity, and the new destination inode/size/nlink1. It handles short writes and performs **no per-file destination fsync, rename or hardlink**.

Success status is `copy_stream_verified_pending_global_barrier`. The receipt includes `destination_stat`, `source_stat`, `bytes`, `sha256`, `source`, `destination`, `touched_directories`, `destination_created`, `file_fsync_performed=False` and `global_barrier_required=True`. This is not a byte readback or durable-publication success. The V3 caller must include the touched directories in its final filesystem/directory barrier and full copied-destination readback, and must still resume the unchanged original H mirror.

If copying fails, the destination may be an incomplete file at its canonical name. It remains unpublished and is deliberately preserved. The original mirror's hash/size gate will reject a bad prefix. There is no automatic removal, retry, reuse of an incomplete prefix or overwrite. The intent journal and failure receipt identify the exact attempted path for explicit diagnosis.

## Owned partial quarantine

`quarantine_owned_partial` is restricted to a singly linked, 3,242,596-byte `EXTERNAL/objects/<expected_sha256>.partial`. The caller supplies the already authorized expected digest and complete pre-operation stamp. The destination must be a distinct path under EXTERNAL with the same basename.

The helper makes an exclusive independent byte copy, fsyncs that new file and its full directory ancestry through EXTERNAL, performs a full readback, and checks the new singleton inode. It then opens the exact source parent and source fd, rechecks both source and durable-copy identities, and emits `portable_quarantine_before_unlink`. Only after that durable event returns does it compare the parent/path/fd identities again and unlink the exact source basename. It immediately records `source_unlinked=True`, emits the observed-unlink event, and fsyncs the source parent. A failure after unlink is reported as such; it is never represented as retained original data.

Success status is `quarantine_independent_copy_durable_source_unlinked`. The receipt includes `before` (original source stamp), `after` (actual new-copy stamp), `source_unlinked`, `destination_durable`, `source_parent_synced_after_unlink`, `independent_copy=True`, and `inode_preserved=False`.

“Independent” here means separate file inode/data storage, not a separate physical device: both quarantine paths are on the external filesystem. Original metadata remains in `before`; inode preservation and mode equivalence are not claimed. The new file uses exclusive creation mode 0600, subject to actual filesystem behavior. The original HOT and canonical CAS authorities are untouched.

## Failure contract

Failures raise `PortableStageError` with a JSON-serializable `.receipt` and the original exception as its cause. The receipt includes the original exception type/error, actual observed source/destination existence and stamps when readable, creation/unlink/durability flags, and any failure of the failure-journal callback. A missing source without a recorded successful unlink is explicitly classified as unconfirmed; it is not mislabeled as retained.

| Boundary | Preserved result |
| --- | --- |
| Existing/competing target | Target is unchanged; source remains; no owned destination is claimed |
| Mid-stream write or stream-SHA failure | Original source and any newly created unpublished destination prefix remain |
| New quarantine file/barrier failure | Original remains; new copy, if any, is retained without a durability-success claim |
| Interruption after durable copy, before source unlink | Both separate singleton files remain |
| Source unlink succeeds, later callback/parent sync fails | Durable destination remains; receipt records observed deletion and incomplete later barrier |

This protocol assumes the caller's controlled-writer quiescence and stable directory identities. It is not a compare-and-unlink primitive against an adversarial concurrent directory owner, and it does not assert persistence when the underlying filesystem reports failure.

## Why no hardlink or rename fallback

A hardlink move can avoid overwrite, but before source unlink the two names refer to one inode with nlink2. It is not an independent backup, and interruption leaves that alias state. It also adds another filesystem capability and link-count transition to the production contract. The chosen direct-copy design avoids both that transition and unsupported `renameat2(RENAME_NOREPLACE)`. There is no ordinary-rename check-then-act fallback.

A local reference fixture demonstrated the link/nlink distinction; a separate root-authorized owned probe was reported by the learning agent on the actual device. That capability observation is separate from this implementation and did not change the selected no-hardlink design.

Primary interface references, consulted without accessing the remote research host:

- Linux man-pages [open(2)](https://man7.org/linux/man-pages/man2/open.2.html): exclusive creation rejects an existing target, including a symlink.
- Linux man-pages [link(2)](https://man7.org/linux/man-pages/man2/link.2.html): a hardlink supplies another name for the same file; existing targets are not overwritten.
- Linux man-pages [fsync(2)](https://man7.org/linux/man-pages/man2/fsync.2.html): file-data synchronization and directory-entry synchronization are separate requirements.

## Local evidence and reuse

Run only the local fixture suite with:

```bash
python -B test_portable_stage156.py
```

The suite creates its temporary files under this same owned directory. It ran 10 tests once: direct success without fsync/rename/link; a competing destination; retained short prefix after write failure; rejected wrong stream hash; independent quarantine and barrier ordering; interruption after durable copy; post-unlink parent-sync failure; a competing quarantine destination; quarantine file-sync failure; and the reference hardlink alias/nlink semantics.

The callback is a collector in tests, so production journal durability is a caller contract. File/dir descriptors, exclusive creation, copying, readback and unlink are real local operations, with selected failures injected. No remote filesystem support or production success is inferred. `PORTABLE_STAGE_CHECKS156.json` pins the tested source and raw log; `PORTABLE_STAGE_LOGS156.tar.gz` contains unchanged copies of the log and checks. No scientific fits, games, harness updates or repository mutations were performed.
