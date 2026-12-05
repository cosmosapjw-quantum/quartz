# Origin156: actual external-filesystem portability recovery

This note changes storage orchestration only. The mathematical results, frozen
scientific producers, rules, models, original HOT adapter, and stage admissions
are unchanged. Operational success belongs to actual receipts, not this note.

## Observed V2 failure

The V2 helper ran for 2,500.4438646459894 wall seconds in its dispatcher (the
helper measured 2,496.9249158650055 seconds, 6.490920079 process-CPU seconds).
It finished its saved plan and failed on the first quarantine move:
`renameat2(RENAME_NOREPLACE)` returned `EINVAL` (22) on the external FUSE/NTFS
filesystem. Its journal contains only `quarantine_intent` and `final`.
No CAS files were staged, no quarantine move completed, and no publication,
STATE update, mirror, checkpoint, or candidate admission occurred.

The source was
`fc218544d1ba0ea1064d52f294385da2d042ba2c444784461ad38cf1f1faaee4`.
The saved plan is 16,571,347 bytes with SHA256
`26edba2f0afde3bc0529203ecbf114d7e340c17278d3669556f1ac11d2c63938`.
An actual post-exit inspection found the original 3,242,596-byte partial
unchanged, the intended target absent, and only empty quarantine directories.
That inspection's receipt SHA256 is
`6e998ec45ac2a0e626dd49daa32f5143b2baf530d12b66bac9c38f0e40299402`.
The external publication remained C05, while Git/HOT remained C06 and the
actual candidate count remained 16.

The plan contains 19,140 rows: 18,423 absent destinations totaling
14,331,722,384 bytes; 96 unchanged published-C05 objects totaling 29,398,130
bytes; and 621 freshly verified existing destinations totaling 1,497,412,201
bytes. Row counts include metadata; the historical CAS coverage is 19,089.

## Actual filesystem probe

A separate, newly created fixture directory reproduced errno 22 on the same
device. Exclusive hardlink creation and `EEXIST` preservation worked, followed
by the expected link-count transition and successful parent-directory fsync.
The observed external mode was 0777 despite more restrictive creation modes.
The actual probe receipt SHA256 is
`33e52c6dfe87ec291628c94f6d987d30f8a7cce997dd0b311dbda1336c5ee7be`.
This was a syscall capability observation, not a power-loss experiment.

## Portable staging contract

V3 consumes the exact failed V2 plan and no-move evidence. It checks all source
and destination identities against that plan and checks the unchanged stage,
harness, STATE, publication and remote Git authority. The previous full reads
are identified as prior observations; they are not reported as new full reads.

New CAS/metadata files are opened directly with `O_CREAT|O_EXCL|O_NOFOLLOW`.
Their names are unpublished staging material until the original mirror verifies
them and advances publication. A failure may leave an incomplete unpublished
canonical-named file; it is retained and requires diagnosis, never an automatic
retry, overwrite or admission. No rename or hardlink is used by this path.

Only the exact owned interrupted partial is relocated by exclusive independent
copy, full SHA readback and file/directory durability, followed by durable
unlink intent and an identity-checked unlink of the old path. The new quarantine
file has its own inode. An unlink followed by a later failure is recorded as an
actual unlink, including in the top-level failure observation.

After staging, one filesystem-wide barrier and the touched directory barriers
precede full destination readback of every new/unindexed object and metadata
file. Only the 96 previously published objects use their unchanged exact C05
STATE stat contract. Existing external hardlink counts are preserved; newly
created independent files require nlink 1. The unchanged original H.mirror(C06)
then performs full HOT validation and its own external material checks before
publication. The final whole-history external restore is still required.

Every failed attempt and source version is retained. The V3 runner executes
the original remaining admissions and publications once, stops on failure,
and performs deletion only through the existing full-restore-gated cleanup
contracts. The user-approved QMC pause is separate operational resource
management; its actual pause/resume status is determined by its guardian
receipts. It is not a controlled speedup experiment.
