#!/usr/bin/env python3
"""Origin165 restore check and duplicate audit from the backup drive (backup verification cost only)."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import common165 as C

PARENT_BRANCH = "research/quartz-origin164-symmetry-regating-hetero-20261208"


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
    tmp = Path(tempfile.mkdtemp(prefix="quartz165_restore_"))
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
                "HEAD:refs/heads/restored165",
            ],
            check=True,
        )
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "restored165"], text=True
        ).strip()
        tree = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "restored165^{tree}"], text=True
        ).strip()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    stores = {
        "origin165": C.BACKUP / "objects",
        "parent164": C.PARENT_BACKUP / "objects",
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
    publication = C.rows(C.BACKUP / "PUBLICATION165.jsonl")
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
            if entry["store"] == "origin165":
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
        schema="origin165_duplicate_audit/v1",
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
        objects_also_in_parent164_store=len(in_parent),
        deleted_objects=0,
        decision=(
            "no object deleted: referenced objects are unique to their manifests; unreferenced objects are "
            "kept as possibly unpublished work; parent164 copies are not duplicated by construction"
        ),
    )
    value = dict(
        schema="origin165_restore_check/v1",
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
        / ("RESTORE165.json" if stage == "C10" else f"RESTORE165_{stage}.json"),
        value,
    )
    C.write(
        C.BACKUP / ("DEDUP165.json" if stage == "C10" else f"DEDUP165_{stage}.json"),
        dedup,
    )
    C.sync_directory(C.BACKUP)
    print(
        "RESTORE165",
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
        "DEDUP165",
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
