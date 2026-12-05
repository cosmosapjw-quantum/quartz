# Origin155 bounded storage and restore-readiness audit

## Disposition

The immediate root-filesystem shortage eased during this audit: available space rose from **8.218 GB to 24.230 GB**, without any cleanup by this reviewer. Keep the current RUN and materialized restore on the root ext4 filesystem, as directed by the root agent. No bulk copy, RUN migration, mount, process stop, code change, backup change, or deletion of existing task data was performed.

The only remote mutation was the explicitly authorized tiny external-filesystem probe. Its private temporary directory and files were removed, and absence of that directory was verified. The external filesystem has ample capacity but does **not** preserve the exact permission modes required by the existing restore contract.

All GB values below are decimal. Exact byte counts and full bounded directory evidence are in `STORAGE_RESTORE_READINESS155.json`.

## Two observed snapshots

| UTC, 2026-12-05 | Root available | Origin155 RUN allocated | Origin155 backup allocated |
|---|---:|---:|---:|
| 00:38:40 | 8,218,263,552 bytes | 2,437,058,560 bytes | 1,645,887,488 bytes |
| 00:40:49 | 24,230,031,360 bytes | 2,729,480,192 bytes | 1,645,887,488 bytes |

The root filesystem is `/dev/nvme0n1p2`, ext4, mounted at `/`. The available-space increase was 16,011,767,808 bytes. Its cause was not investigated; unrelated jobs were active, and none was touched. Acquisition was also still increasing the155 RUN, so these are timestamped observations rather than a stable reservation.

The first snapshot also observed `/dev/sda2`, fuseblk, mounted at `/mnt/extdrive`, with 1,522,223,980,544 available bytes. No additional capacity or mount experiment was pursued after the root agent ended that branch of the task.

## Exact task directories inspected

| Path | Allocated bytes at detailed snapshot | Treatment |
|---|---:|---|
| `/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_20261205` | 261,844,992 | Immutable parent worktree; preserve |
| `/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_run_20261205` | 8,595,496,960 | Historical scientific data; preserve except a separately approved reproducible build tree |
| `/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_20261205` | 271,781,888 | Current worktree; preserve |
| `/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_run_20261205` | 2,729,480,192 | Active acquisition; untouched |
| `/home/cosmosapjw/Dropbox/personal_projects/quartz_origin154_cpu_memory_backups` | 6,682,136,576 | Durable history/CAS; preserve |
| `/home/cosmosapjw/Dropbox/personal_projects/quartz_origin155_causal_memory_backups` | 1,645,887,488 | Durable current backup; preserve |

Sizes use `du -x -B1`. Nested sizes are not additive, and separately measured directories can share hardlinked blocks. No byte-identical duplicate backup was independently validated as removable. The larger duplicate-bundle/CAS investigation was explicitly discontinued after the capacity improvement; this report authorizes no deletion of bundles, raw CAS objects, manifests, history, or scientific data.

The bounded immediate-entry search in `/tmp`, `/var/tmp`, and the declared research/backup parents found no stale `quartz154-restore-*` or `quartz155-restore-*` tree. This was not an unrestricted whole-disk search.

## Conditional build-tree candidates

| Exact candidate | Observed allocated bytes | Conditions before any root-owned removal |
|---|---:|---|
| `/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_run_20261205/target` | 1,299,226,624 | Verify the required native154 binary is independently preserved and byte-verified; verify no build or runtime dependency remains |
| `/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_run_20261205/target` | 173,559,808 | Wait for task/build quiescence and a verified checkpoint; independently verify the retained native155 binary |

The154 tree contains 1,152,753,664 allocated bytes under `target/debug` and 146,460,672 under `target/release`. The155 release tree accounts for 173,547,520 bytes. Together the candidate roots account for about **1.473 GB** in this measurement. These numbers are potential upper estimates of reclaimable space, not a guarantee: hardlinks outside the tree or open files can prevent immediate reclamation.

The checkpoint code excludes `target` from RUN object backup. These directories are reproducible build products, but this audit did not certify them unused or remove them. The root agent owns any later decision, after independently checking the preserved binary.

## Tiny external-filesystem probe

The private probe directory was `/mnt/extdrive/quartz155-storage-probe-7n_trwtj`. The main payload was 24 bytes. The receipt records:

| Operation | Result |
|---|---|
| Write, read back, and payload SHA256 | Succeeded |
| Set file mode0775, then stat | Observed0777: exact-mode check failed |
| Set file mode0644, then stat | Observed0777: exact-mode check failed |
| Hardlink creation and same device/inode, link count2 | Succeeded |
| `os.replace` over an existing tiny file | Succeeded |
| Private probe cleanup and absence check | Succeeded |

Consequently, a direct materialized restore on the current fuseblk mount would fail the existing exact-mode checks. A direct RUN migration there could not be described as permission-preserving. No mode checks were weakened; no mount, FUSE setup, filesystem change, or migration was attempted.

The audit also observed that the current remote restore helper still used `quartz_origin155_cpu_memory_20261205` in both its docs-relative path and RUN basename, while the actual155 paths use `causal_memory`. This was reported to the root and native implementation agent. The native agent acknowledged ownership of the narrow correction. This reviewer changed no restore source.

## Peak-space planning

The fitting contract's raw gradient payload bound is **1,816,802,304 bytes**, before small manifests and container overhead. Compression savings should not be assumed when reserving space. Teacher/search logs, games, and retained historical CAS versions make the final RUN size an empirical quantity.

A useful planning expression, with the measured current RUN size `R0=2.729480192 GB`, is:

$$
\text{additional peak} \approx 2(R-R_0)+R+1\,\mathrm{GB}+H.
$$

Here `R` is the final RUN footprint; the two growth terms represent new live data and an additional durable CAS copy; another `R` allows full restore materialization. The 1 GB term is a planning allowance for Git materialization, asset copies, and temporary files, not a measured upper bound. `H` represents additional retained intermediate versions and other unmodelled overhead. Other user jobs can independently change free space.

| Assumed final RUN | Additional peak before H | Remaining from observed24.230 GB |
|---|---:|---:|
| 8 GB | 19.541 GB | 4.689 GB |
| 10 GB | 25.541 GB | -1.311 GB |
| 12 GB | 31.541 GB | -7.311 GB |

This is a scenario estimate, not a completion-space certificate. It explains why 24.230 GB resolves the immediate acquisition pressure while disk checks remain necessary before later science, backup, and final restore. Before restore, use the actual selected checkpoint's materialized-file byte total and measured asset/Git requirements; retain headroom for historical versions and unrelated activity.

## Handoff

The root agent reported verified C06 head `69c7e56c29f86eef49c18152b2af9ea5a3ff68a0`. This audit did not independently rerun publication or restore verification. Keep Dropbox backup durability and the present ext4 execution layout. Check free space at phase boundaries, consider only the conditional reproducible target directories if needed, and perform no cleanup now solely on this report.

The audit is quiescent. Existing code, RUN data, backups, parent worktree, and unrelated jobs remain untouched.
