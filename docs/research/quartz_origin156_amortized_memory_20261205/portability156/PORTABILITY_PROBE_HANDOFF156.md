# Origin156 owned filesystem capability observation

This is an actual filesystem probe in newly created fixtures, not a scientific trial or a production backup transition. Production EXTERNAL, HOT, RUN, STATE, PUBLICATION and D files were not opened by the probe. The only unlink was the newly created `source/link.bin`, after its corresponding target had been verified and its parent directory fsynced. The bytes remained at `target/link.bin`.

## Execution and identities

- One dispatch, PID **1846730**, actual process exit **0**. Remote Desktop Commander reported process runtime **8.86 s**; the receipt records **5.883382654021261 s** for the capability observations before writing the final receipts.
- Source: `fs_portability_probe156.py`, **11,157 bytes**, SHA256 `0d6c3eae23799e20449bad794666f3fbf06dbbe2f044dadf0e8b3ec7ca577d24`.
- Preserved remote source: `/home/cosmosapjw/quantum/research/quartz_origin156_operations_20261205/fs_portability_probe156.py`.
- Attempt: `/mnt/extdrive/QuartzResearch/quartz_origin156_fs_probe_20261205/attempt-1796456783243217855-e856de209276407683847ada970f38cb`.
- Identical result receipts: mainOPS `FS_PORTABILITY_PROBE156.json` and the attempt directory's `FS_PORTABILITY_PROBE156.json`, **7,023 bytes**, SHA256 `33e52c6dfe87ec291628c94f6d987d30f8a7cce997dd0b311dbda1336c5ee7be`. Both exclusive writes, full readbacks, regular-file fsyncs and parent-directory fsyncs completed. No receipt persistence errors were reported. The local downloaded JSON has the same byte digest.

## Observed results

| Check | Actual observation |
|---|---|
| `renameat2(RENAME_NOREPLACE)` with a fresh source and absent target | `EINVAL`, errno **22**, elapsed **0.0005125229945406318 s**. Source stamp and bytes remained unchanged and target remained absent. No rename fallback ran. |
| `os.link(..., follow_symlinks=False)` to an absent target | Succeeded, elapsed **0.004329660005168989 s**. Both endpoints were device **2050**, inode **327860**, with `nlink=2`, and the target byte digest matched. |
| Link a different newly created source onto the existing owned target | `EEXIST`, errno **17**. Both existing fixture identities and byte digests remained unchanged. |
| Unlink the owned original hardlink path | Target retained the same inode and bytes with `nlink=1`; source path was absent. |
| Target-parent fsync before source unlink | Succeeded, **1.2978015599946957 s**. |
| Source-parent fsync after source unlink | Succeeded, **1.2253850570123177 s**. |
| Target-parent fsync after source unlink | Succeeded, **0.00009785598376765847 s**. |
| Attempt/base/new-directory ancestry fsync | Succeeded. |

The full receipt contains inode/device/mode/time metadata, `statvfs`, kernel identification, the exact operations, timings and source identity. Requested POSIX creation modes and the observed mount-provided modes are distinct: these external fixture entries were reported with mode 0777. This probe establishes the observed syscall behavior in this attempt. It does not test a power interruption, guarantee behavior on every filesystem, or authorize a change to the production recovery method.

All remaining fixtures and both receipts were left in place. There was no retry, production fallback, research run, checkpoint, publication or cleanup beyond the single expressly authorized fixture-source unlink.
