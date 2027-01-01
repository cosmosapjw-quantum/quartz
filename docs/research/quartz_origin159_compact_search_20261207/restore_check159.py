#!/usr/bin/env python3
"""Origin159 restore check from the backup drive (publication cost; not scientific computation).

1. Clone only the Origin158 parent branch from the local repository into a temporary
   directory (history up to the parent head), fetch the latest Origin159 incremental bundle
   from the backup drive into it, and compare the restored head and tree with the published
   remote head.
2. Materialize every raw entry of the latest stage manifest from its named store
   (origin159 objects or the retained parent158 objects) and re-hash it.
3. Report which cumulative bundles remain and that each removed bundle's head is an
   ancestor of the restored head (coverage), then write RESTORE159.json on the backup drive.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import common159 as C


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main(stage):
    t0, c0 = time.perf_counter(), time.process_time()
    manifest = C.read(C.BACKUP / f"MANIFEST-{stage}.json")
    bundle = C.BACKUP / manifest["bundle"]
    assert sha(bundle) == manifest["bundle_sha256"]
    remote_head = C.git("ls-remote", "origin", "refs/heads/" + C.BRANCH).split()[0]
    tmp = Path(tempfile.mkdtemp(prefix="quartz159_restore_"))
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--no-checkout",
                "--single-branch",
                "--branch",
                "research/quartz-origin158-variance-reuse-20261206",
                str(C.ROOT),
                str(tmp / "repo"),
            ],
            check=True,
        )
        repo = tmp / "repo"
        parent_head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        assert parent_head == C.PARENT, (
            "parent branch head differs from the recorded parent"
        )
        subprocess.run(
            ["git", "-C", str(repo), "bundle", "verify", str(bundle)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "fetch",
                "-q",
                str(bundle),
                "HEAD:refs/heads/restored159",
            ],
            check=True,
        )
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "restored159"], text=True
        ).strip()
        tree = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "restored159^{tree}"], text=True
        ).strip()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    stores = {
        "origin159": C.BACKUP / "objects",
        "parent158": C.PARENT_BACKUP / "objects",
    }
    bad, total = [], 0
    for rel, entry in manifest["raw_files"].items():
        obj = stores[entry["store"]] / entry["sha256"]
        if (
            not obj.is_file()
            or obj.stat().st_size != entry["bytes"]
            or sha(obj) != entry["sha256"]
        ):
            bad.append(rel)
        total += entry["bytes"]
    remaining = sorted(p.name for p in C.BACKUP.glob("*.bundle"))
    covered = []
    for prior in C.rows(C.BACKUP / "PUBLICATION159.jsonl"):
        r = subprocess.run(
            ["git", "merge-base", "--is-ancestor", prior["head"], head], cwd=C.ROOT
        )
        covered.append(
            dict(
                stage=prior["stage"],
                head=prior["head"],
                ancestor_of_restored=r.returncode == 0,
            )
        )
    value = dict(
        schema="origin159_restore_check/v1",
        stage=stage,
        bundle=bundle.name,
        bundle_sha256=manifest["bundle_sha256"],
        restored_head=head,
        restored_tree=tree,
        manifest_head=manifest["head"],
        manifest_tree=manifest["tree"],
        remote_head=remote_head,
        head_matches=head == manifest["head"] == remote_head
        and tree == manifest["tree"],
        raw_files=len(manifest["raw_files"]),
        raw_bytes=total,
        raw_failures=bad,
        deferred_in_manifest=manifest["readback"].get("deferred_active_files", []),
        remaining_bundles=remaining,
        prior_stage_heads_covered=covered,
        all_prior_heads_covered=all(c["ancestor_of_restored"] for c in covered),
        cost=dict(
            cpu_seconds=time.process_time() - c0,
            wall_seconds=time.perf_counter() - t0,
            scope="backup verification only; not scientific computation",
        ),
    )
    C.write(C.BACKUP / "RESTORE159.json", value)
    C.sync_directory(C.BACKUP)
    print(
        "RESTORE159",
        json.dumps(
            {
                k: value[k]
                for k in (
                    "head_matches",
                    "raw_files",
                    "raw_bytes",
                    "remaining_bundles",
                    "all_prior_heads_covered",
                )
            }
        ),
        "failures",
        len(bad),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
