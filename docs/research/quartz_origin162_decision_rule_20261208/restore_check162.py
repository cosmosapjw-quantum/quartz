#!/usr/bin/env python3
"""Origin162 (derived from restore_check161.py: identifiers 161 -> 162, parent 160 -> 161) restore check and duplicate audit from the backup drive (publication cost; not scientific computation).

1. Clone only the Origin161 parent branch from the local repository into a temporary directory (history up to the
   parent head), fetch the latest Origin162 incremental bundle from the backup drive into it, and compare the
   restored head and tree with the published remote head.
2. Materialize every raw entry of the latest stage manifest from its named store (origin162 objects or the retained
   parent161 objects) and re-hash it.
3. Coverage: every earlier stage head of PUBLICATION162.jsonl is an ancestor of the restored head, so the stage
   bundles removed at the checkpoints were duplicates of the retained one.
4. Duplicate audit (DEDUP162.json): objects of the origin162 store referenced by any stage manifest, objects
   referenced by no manifest, and objects whose SHA also exists in the parent161 store. Nothing is deleted here:
   every object referenced by a manifest is unique to the record that names it, and unreferenced objects are kept
   as unpublished work unless a later explicit audit shows them to be copies.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import common162 as C

PARENT_BRANCH = "research/quartz-origin161-distill-deploy-20261207"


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
    tmp = Path(tempfile.mkdtemp(prefix="quartz162_restore_"))
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--no-checkout",
                "--single-branch",
                "--branch",
                PARENT_BRANCH,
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
                "HEAD:refs/heads/restored162",
            ],
            check=True,
        )
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "restored162"], text=True
        ).strip()
        tree = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "restored162^{tree}"], text=True
        ).strip()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    stores = {
        "origin162": C.BACKUP / "objects",
        "parent161": C.PARENT_BACKUP / "objects",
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
    publication = C.rows(C.BACKUP / "PUBLICATION162.jsonl")
    for prior in publication:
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
    referenced = set()
    for m in sorted(C.BACKUP.glob("MANIFEST-*.json")):
        for entry in C.read(m)["raw_files"].values():
            if entry["store"] == "origin162":
                referenced.add(entry["sha256"])
    present = {
        p.name: p.stat().st_size
        for p in (C.BACKUP / "objects").iterdir()
        if p.is_file() and not p.name.endswith(".partial")
    }
    in_parent = sorted(
        k for k in present if (C.PARENT_BACKUP / "objects" / k).is_file()
    )
    unreferenced = sorted(k for k in present if k not in referenced)
    dedup = dict(
        schema="origin162_duplicate_audit/v1",
        stage=stage,
        removed_stage_bundles=[
            b
            for p in publication
            for b in p.get("removed_duplicate_cumulative_bundles", [])
        ],
        removal_rule="a stage bundle is removed only after the next bundle verifies and its head is an ancestor of the new head",
        retained_bundles=remaining,
        objects_present=len(present),
        objects_bytes=sum(present.values()),
        objects_referenced_by_manifests=len(referenced & set(present)),
        objects_unreferenced=len(unreferenced),
        objects_unreferenced_bytes=sum(present[k] for k in unreferenced),
        objects_also_in_parent161_store=len(in_parent),
        deleted_objects=0,
        decision=(
            "no object deleted: referenced objects are unique to their manifests; unreferenced objects are "
            "kept as possibly unpublished work; parent161 copies are not duplicated by construction"
        ),
    )
    value = dict(
        schema="origin162_restore_check/v1",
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
    C.write(
        C.BACKUP
        / ("RESTORE162.json" if stage == "C10" else f"RESTORE162_{stage}.json"),
        value,
    )
    C.write(
        C.BACKUP / ("DEDUP162.json" if stage == "C10" else f"DEDUP162_{stage}.json"),
        dedup,
    )
    C.sync_directory(C.BACKUP)
    print(
        "RESTORE162",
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
        "DEDUP162",
        json.dumps(
            {
                k: dedup[k]
                for k in ("objects_present", "objects_unreferenced", "deleted_objects")
            }
        ),
        flush=True,
    )
    return value


if __name__ == "__main__":
    main(sys.argv[1])
