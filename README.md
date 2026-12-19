# QUARTZ v1.2 convergence: evidence branch

Evidence for the plan `docs/superpowers/plans/quartz-v1.2-20261215/` (plan commit
`bfefd9b18ab38f29e7b63efd72fa74670fe7dd95`, parent v1.1.0 `d62739947d4f`). The code under study is on
`research/quartz-v1.2-convergence-20261215` (path S); the earlier research path F is the local branch
`research/quartz-v1.2-opt-20261215` (`a1fdf4e1`, not published).

Layout:

- `runs/v12conv/attempt-<k>/<node>/`: `receipt.json` (node, attempt, parents, status, verdict, research
  commit and tree, commands, exit codes, environment, SHA-256 of every output), the node artifact named in
  the plan, small supporting files, and `raw_manifest.sha256` (SHA-256 of every file in the node's raw
  directory, including raw data kept off GitHub).
- `scripts/`: the scripts that produced the evidence.
- `journal/ledger.jsonl`: append-only record, written after each node's push, of the pushed evidence and
  research commits (checked with `git ls-remote`) and the digests of the external backup with its restore
  check. It is kept apart from the receipts so that no file has to contain the hash of its own commit.

Raw data and backups: external drive `QuartzResearch/quartz_v12_convergence_backups/` holds
`research.bundle` (v1.1.0..research branch), `evidence.bundle` (this branch), `latest.zip` (the run
directory: scripts and every attempt's raw files) and `MANIFEST.sha256`; `manifests/` keeps each node's raw
manifest. Restore: `git clone evidence.bundle`, `git fetch research.bundle` into a clone of the public
repository (the bundle's prerequisite is v1.1.0), `unzip latest.zip` and check `raw_manifest.sha256`.

A node counts as done only when its receipt, push, remote check and backup restore check are all recorded.
`check_plan.py --done` receives only such nodes.

From M02, restore NPZ inputs after extracting latest.zip. Within the restored
tree use the backup directory as B and run the following commands.

```bash
while read -r hash path; do
    mkdir -p "$(dirname "$path")"
    cp "$B/arrays/$hash.npz" "$path"
done < arrays.sha256
sha256sum -c arrays.sha256
```
