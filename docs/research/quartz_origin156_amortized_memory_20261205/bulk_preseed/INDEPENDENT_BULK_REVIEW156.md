# C06 optional bulk staging and mirror-only resume: independent review

**Final bounded verdict: no concrete blocker found in the reviewed source. One independent run of the focused 13-test suite passed. Actual storage execution, filesystem support, mirror completion and performance are separate runtime observations.** Root has reported dispatching one actual helper process; this reviewer has not observed its completion or accessed the remote machine.

## Exact source and input identities

| Artifact | SHA256 |
| --- | --- |
| bulk_preseed_c06_156.py | `bde0a3da50b113796af37c9d99f69dd7b5b9f17e57930dd8440dc70ae4969b0a` |
| test_bulk_preseed_c06_156.py | `0f1f0b73dad2e771e3f3e2503d725a622b1b1acabd91b8a850c73fa30613e609` |
| original hot_backup156.py | `78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac` |
| original cleanup_hot_backup156.py | `5c45d96bc731976878da80e1be86d07523be37e9f43e1f83e750dc2e063cfa26` |
| frozen common156.py | `0ee03cadfc579b39fd24d5860bf1f8f155d9d018ec0e4a4b712c98a02e8cf42e` |
| root mirror-only resume wrapper | `e1d58daca2ef73e59a383c03b99597afecd51ef7d558fe9583b798924174e14a` |
| actual interruption receipt | `788a320e0e6cf3de5852612c3c2dcc1b3fe7b137fff272e66151c1797f52110e` |
| actual post-interruption partial inventory | `5719d4f8e01865318139883d2d3800f677ccafd5aad4fcd66244d1651f735a74` |

Both input JSON files were read from the local downloaded copies under `inputs/`. Their schemas and pins match the helper. They record the owned SIGTERM/SIGINT processes, fixed C06 head and C05/C06 boundary, and one exact 3,242,596-byte partial. The helper does not fabricate uncollected process startticks; any recorded PID currently existing causes refusal, including PID reuse. Its separate process census remains explicitly incomplete and relies on root-controlled writer quiescence.

## Publication compatibility

The helper never calls `H.mirror`, never changes STATE or the publication ledger, never deletes a file, and never changes the pinned adapter/common/checker. It verifies the actual interrupted C05/C06 boundary, exact HOT head/tree/manifest and counts, complete old C05 CAS stat coverage and the remote HEAD before staging.

Every declared unique HOT CAS source is fully hashed with exact size, nlink1 and stable before/opened/after identity. Existing external destinations are fully hashed and preserved. New source copies use exclusive temporary-file creation, a streaming expected hash, source identity checks and atomic `renameat2(RENAME_NOREPLACE)`. Source and destination are on the separately checked devices; new staged files are independent regular files. No fallback can overwrite an existing destination.

The original unchanged `H.mirror('C06')` reads HOT with `full_cas=True`. A staged external digest not in the C05 saved stat map, or with a different stat, is fully rehashed. Metadata is fully compared and authorities, bundle, remote HEAD and all collected object stats are verified before ledger publication. The original completion receipt and STATE update remain under that original code. Bulk staging therefore supplies inputs to the original publication gates; it does not weaken or replace those gates.

## Partial preservation and durability ordering

Unknown or missing active partials cause refusal before staging mutation. Only the exact root-owned post-exit inventory may be moved to the fixed quarantine namespace. A local durable intent journal precedes each move. The no-replace rename retains the inode and exact bytes, while a new post-move stat records the legitimate ctime change. The original interruption and inventory remain untouched.

After all exclusive copies are closed, the helper issues one explicit `syncfs` call on the external filesystem descriptor and checks its return/errno. It then fsyncs every touched directory and its bounded ancestry, including the original partial parent and new quarantine parents, before full destination readback. The final source, destination and quarantine stats and pinned authorities are checked again. Success means only `unpublished_staging_barrier_and_readback_verified`.

Barrier, directory-sync, identity or readback errors retain staged material and quarantine bytes and preserve the local append-only journal and failure result. There is no deletion/rollback branch, automatic retry or automatic mirror. A failure may leave an incomplete `.partial` or a completed unpublished prefix; the plan and intent journal provide the exact paths for explicit diagnosis. This is not a promise that a failed underlying storage device can always persist a failure receipt.

## Independent focused verification

`INDEPENDENT_BULK_CHECKS156.json` records the actual independent run: **13 tests, 0 failures, 0 errors**, with the same source SHA before and after. Raw log SHA256: `209ed0142efd55bc596d12c8911fe4b19ccb335269b8ecc1de9f6b7702d75182`.

The tests used actual temporary exclusive file writes, actual no-replace rename calls, file/directory fsync descriptors and whole-byte readbacks. They covered the single-barrier order and absence of external regular-file per-file fsync, original-mirror acceptance and full rehash of unknown staged CAS, exact owned partial handling, unknown partial/conflicting destination refusal, real no-replace preservation, syncfs/dirsync failure preservation, post-barrier corruption, late source/destination mutation, actual receipt-pin rejection and a live recorded PID, and wrong-stage/HEAD refusal.

The filesystem-wide `syncfs` function, independent mount identities, quiescence and Git/remote operations were mocked in the fixture. The original mirror integration used temporary packages; it was not a production publication. These tests do not establish actual external filesystem support, power-loss durability, device throughput or completion of the live helper.

## Mirror-only resume wrapper

The small root wrapper was source-reviewed only. It requires the actual successful staging receipt and current helper source SHA, one syncfs, complete C06 source-CAS count, C05 STATE, exact H16 hash and HEAD, 16 stage lines and the recorded interrupted failure. It preserves the old log/dispatch as attempt02, calls only `H.mirror('C06')`, and writes the standard dispatch after verifying actual C06 package/STATE completion. It never re-admits a candidate or repeats `checkpoint`. That output is compatible with `publish_remaining156.py`'s prior-dispatch preservation.

Root must run the wrapper with assertions enabled, after observing the actual helper's successful exit and exact result path. This reviewer did not launch the wrapper or test its production conditions. No new audit framework or optional test loop is needed before the authorized actual run.

## Scope retained

There were no remote calls, production file edits, science-input changes, harness credits, model fits, games or changes to an original protected source during this independent review. The staged-only storage optimization adds no scientific performance evidence. The raw test log is to be packaged without changing its bytes; the JSON record pins those bytes separately.
