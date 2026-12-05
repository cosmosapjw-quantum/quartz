# Independent HOT backup review — Origin155

**Disposition: no remaining blocker found for parent execution of the reviewed adapter under the stated serial-execution assumptions.** This is a local implementation review with eight passing tiny tests. It is not a receipt for an actual remote backup, checkpoint, publication, or restore.

## Exact identities

| Source | SHA-256 |
|---|---|
| `storage_agent/hot_backup155.py` | `75654ca1ef1e9dcbea092cce48c8e4c0bc1876f4051aae2a633791b3707b2471` |
| `storage_agent/test_hot_backup155.py` | `e7a492e9f968d6bbe1e37eea68ff4b92d21d5a7d005a9646c20641c2e5d607b7` |
| `proof_agent/test_hot_backup_review155.py` | `3ef145395ad4a4c955c9a2c97e561902689486b5f89a33d18fb2edd80a64632e` |
| Frozen `common155.py` | `56c7eddd8e999c501dceb828653e1fcec2cefd4f01f42fc88917aa177445ab49` |
| Frozen `restore_agent/restore155.py` | `7be24c8f1bb74db9bdeceb7eb2d07afe04d2d4f988dbcb5896370c9458ed7469` |

All five identities were checked before and after the local test run and remained unchanged. The companion JSON contains absolute paths and byte counts.

## Closed recovery defect

The earlier `de4b0517...` adapter advanced `STATE155.json` before copying the MIRROR completion receipt externally. A receipt-copy failure after publication therefore left the external ledger and STATE both advanced. The advertised mirror-only retry required one new publication record and could no longer proceed.

The reviewed source advances STATE only after the mirrored receipt succeeds. On a receipt failure, the prior STATE remains available while the external ledger may already equal the new ledger. Retry revalidates material, rehashes newly copied objects absent from the old state, tolerates an already-removed exact old bundle, mirrors a fresh receipt, and then advances STATE. The injected failure/retry test passed in the independent run.

## Storage and publication findings

**Independent copies and historical coverage.** Prepare requires a fresh HOT directory and copies objects into new regular files, checking source stability, the expected digest, independent readback, and link count. The later full-HOT check rejects a symlink or an object with link count other than one. RUN symlinks can supply bytes but are not recreated as HOT aliases. Preseeding uses the frozen checkpoint's RUN filter and avoids its inherited154 hardlink branch, provided RUN remains quiescent between preseed and checkpoint.

Every retained publication manifest contributes to the CAS union. Published manifest identities, declared sizes, the exact two saved restore tools, BASE metadata and bundle, and the latest cumulative bundle are checked. The bootstrap binds its exact C08 constants and expected 21,572-object union. This review did not independently fetch the real remote C08 package. A tiny fixture using the actual `package` function confirmed that corruption of an object referenced only by an older manifest is rejected.

**Mirror order and reuse scope.** Missing external CAS objects are copied from fully verified HOT. Changed or previously unindexed existing objects are fully hashed. Existing objects with the same previously captured stat are reused without another byte hash; the receipt says this explicitly. The final lstat optimization retains the actual verified token and checks every token again immediately before publication. It does not convert stat equality into a fresh byte-integrity proof.

New material, metadata, authorities, bundle checks, and remote HEAD checks precede replacement of the external publication ledger. The new ledger must extend the old exact prefix by one C09 or C10 record. Superseded-bundle scope is validated before publication; removal occurs afterward and additionally requires the old published hash and ancestor proof. BASE, the current bundle, unlisted files, CAS, manifests, history, and the logical backup alias are outside the cleanup target set. The adapter exposes no HOT deletion command.

**Late READBACK files.** Each mirror enumerates HOT metadata afresh. A HOT `READBACK-C09.json` created after the completed C09 mirror will therefore be copied during the C10 mirror. An external-only READBACK remains in place. A same-name byte conflict causes rejection, not replacement. Completed same-stage replay after STATE advancement is intentionally unsupported; the tested retry concerns failure before STATE advancement. The independent metadata fixture observed a newly added READBACK file.

**Frozen restore compatibility.** All manifests, helper copies, bundles, and `BASE155.json` retain their exact bytes. The restore helper treats the historical absolute base path as provenance and resolves its basename within the supplied backup directory. It then fully verifies the current and historical CAS union, checks an isolated Git checkout, and materializes regular RUN files with their recorded modes. Thus the external CAS files' storage modes do not determine restored RUN modes. Final materialization must use the mode-capable root filesystem; the external backup remains the byte source.

## Verification and limits

The independent run completed **8/8 tests, exit 0**: the author's six tests, including publication ordering, missing-CAS repair, exact cleanup scope, and post-publication receipt failure/retry; plus two reviewer tests covering the real historical-union checker, corruption rejection, hardlink rejection, and late READBACK discovery. Git, remote identity, and the package wrapper are mocked in the author's small mirror test. The reviewer package fixtures use synthetic bundle bytes and make no Git-validity claim.

Evidence:

- `HOT_BACKUP_REVIEW155_TEST.log`: `4453647321429aa5d104386ecf263e2b4af15e95c7517a6dd12446dcaa5a411e`.
- `HOT_BACKUP_REVIEW155_TEST_RECEIPT.json`: `f7bdbba012f0e7d436373a2f34e8c64f94cd8740bef00d863e97ae6712f899d8`.

The parent must serialize the operations, keep RUN and backup inputs quiescent, and invoke Python with `-B` or `PYTHONDONTWRITEBYTECODE=1` to avoid incidental import bytecode. Unpublished partial files are preserved on copy failure and may require bounded manual review; this is not an automatic recovery mechanism for every interruption.

**The full final C10 restore from EXTERNAL remains required before HOT cleanup.** It was not run by this reviewer. No actual remote process or mutation, scientific job, Git publication, or real backup modification occurred. Power-loss durability, directory-fsync behavior, Dropbox cloud synchronization, and corruption preserving stat identity were not established by these tests. Only reviewer artifacts and cleaned-up tiny temporary test directories were written.
