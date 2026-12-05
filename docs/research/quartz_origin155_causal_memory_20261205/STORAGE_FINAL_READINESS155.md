# Origin155 final storage readiness

Recorded 2026-12-05 01:41:09 UTC / 10:41:09 KST. **Provisional capacity assessment;
full C09/C10 restore has not been run by this task.**

The latest read-only observation reports **27,597,049,856 bytes free on root
ext4**. The parent has therefore instructed that the Origin154 backup and both
build caches remain unchanged. Keep the existing155 backup on the external device
and use mode-preserving ext4 for the materialized restore, subject to a fresh
capacity check immediately before each restore.

## Space observations

| Observation, in order | Root available bytes |
|---|---:|
| Parent's initial snapshot | 8,623,296,512 |
| Read-only metadata process 785937 | 7,086,628,864 |
| Read-only cache/process inspection 806703 | 27,597,049,856 |

The two direct observations differ by +20,510,420,992 bytes. This task did not
investigate or attribute that change and performed no remote writes or cleanup.
The timestamp above records report assembly. Earlier inspection scripts did not
record exact wall timestamps; process IDs identify their order without inventing
times.

Against the parent's C07 manifest RUN payload of 10,635,307,415 bytes, the latest
observation leaves **16,961,742,441 bytes before additional restore overhead**.
This arithmetic does not account for subsequent selected-stage growth, Git
checkout, asset mirror, logs or safety margin. The parent will recheck both free
space and the selected manifest after C08 completes and immediately before
C09/C10 restoration. No restoration PASS claim follows from capacity alone.

## Origin154 backup remains intact

The existing logical directory contains 8,524 regular files, 6,660,662,918 logical
bytes and 6,682,136,576 allocated bytes. No symlinks or special files were found.
All file modes were 0664. Latest publication is C10 at
`25db97642444e38c74facf7eca6fa0ad120a681f`; all 20 saved publication manifest byte
hashes were checked. The 8,374 CAS names exactly match the union referenced by
those manifests, with 8,368 current C10 objects. Full CAS bytes were not rehashed
in this preparation task. No relocation destination was created.

`common155` and the existing preseed wrapper use the logical154 backup path.
Retain the preseed wrapper: it copies and verifies missing inherited objects
before the frozen checkpoint, avoiding cross-device `os.link` failures with the
current layout. Nothing in frozen common/core or the restore helper was changed.

## Build caches: observed facts, no deletion

| Exact RUN target directory | Allocated bytes | Copied runtime binary |
|---|---:|---|
| `quartz_origin154_cpu_memory_run_20261205/target` | 1,299,226,624 | Matches RELEASE154 |
| `quartz_origin155_causal_memory_run_20261205/target` | 173,559,808 | Matches RELEASE155 |

The total conditional cache space is 1,472,786,432 bytes. Both target directories
are regular directories, not symlinks. Copied binary SHA-256 values are:

- 154: `9e35dfbe26a979aa7087cfe905283b52755598d2a2be7f97e9433488dd73b0fd`.
- 155: `68499a1090c4e6c7e4d57f925330363235c0b0527249231a4b44ce64f39b8d51`.

No references to those targets were found among readable same-UID process maps,
open descriptors, executable or working-directory links. No readable compiler
process names were present. Five protected same-UID infrastructure processes
(systemd, sd-pam, ssh-agent and gpg-agent) were unreadable. **This is not a
complete process census.** No cache deletion is authorized or performed; any
future scoped cleanup needs a fresh identity and relevant-process check.

## Unused reserve utility

A local relocation utility and nine passing local tests remain under
`origin155_build/storage_agent/`. The utility would verify all source bytes,
publication manifests, saved helpers, historical CAS and isolated Git bundle
history before copying; verify the exact destination; atomically exchange the
logical directory with a symlink with rollback; perform logical-path readback;
and only then remove the verified old duplicate. Original modes are retained in
an audit inventory because the external filesystem exposes 0777. No RUN mode
requirements are weakened.

The utility was **not uploaded or executed remotely** and is not needed under
the latest provisional headroom. It requires an explicit execution flag and a
matching completed/latest C08 publication. The local tests concern disposable
temporary directories and a small synthetic Git history, not an actual migration.

Do not upload the stale local top-level `origin155_build/restore155.py`. The
reviewed deployed helper's expected SHA is
`7be24c8f1bb74db9bdeceb7eb2d07afe04d2d4f988dbcb5896370c9458ed7469`.
Only this readiness note and its JSON companion need publication for this task.
