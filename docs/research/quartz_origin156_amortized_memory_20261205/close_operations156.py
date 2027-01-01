#!/usr/bin/env python3
"""Record completed Origin156 operations after immutable C10 publication.

This script creates evidence only. It does not publish Git, mutate scientific
data, promote a model, retry a stage, or delete backups.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
D = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
OPS = ROOT.parent / "quartz_origin156_operations_20261205"
EXTERNAL = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"
)
HOT = ROOT.parent / "quartz_origin156_backup_hot_20261205"
HOTOPS = HOT.with_name(HOT.name + "_operations")
PARENT = ROOT.parent / "quartz_origin155_causal_memory_20261205"
BASE = "33dab1ff1a06b162fdb64c5401159fb22ff58026"
BRANCH = "research/quartz-origin156-amortized-memory-20261205"
ORDER = [f"{p}{i:02}" for p in ("R", "C") for i in range(1, 11)]


def identity(path):
    path = Path(path)
    before = path.stat()
    assert path.is_file() and not path.is_symlink()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    after = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    assert tuple(getattr(before, x) for x in fields) == tuple(
        getattr(after, x) for x in fields
    )
    return dict(path=str(path), sha256=h.hexdigest(), bytes=before.st_size)


def read(path):
    before = identity(path)
    value = json.loads(Path(path).read_text())
    assert identity(path) == before
    return value, before


def git(*args, root=ROOT):
    return subprocess.check_output(
        ["git", *args], cwd=root, text=True, timeout=180
    ).strip()


def only(pattern):
    paths = list(EXTERNAL.glob(pattern))
    assert len(paths) == 1, (pattern, paths)
    return paths[0]


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path.parent)
    assert path.read_bytes() == raw
    return identity(path)


def main():
    assert __debug__ and len(sys.argv) == 1
    assert not (OPS / "FINAL_CLOSURE156.json").exists()
    assert not (EXTERNAL / "FINAL_CLOSURE156.json").exists()
    publication_path = EXTERNAL / "PUBLICATION156.jsonl"
    publication_identity = identity(publication_path)
    publications = [json.loads(x) for x in publication_path.read_text().splitlines()]
    assert [x["stage"] for x in publications] == ORDER
    latest = publications[-1]
    assert latest["stage"] == "C10" and latest["head"] == latest["remote"]
    head, tree = latest["head"], latest["tree"]
    assert git("branch", "--show-current") == BRANCH
    assert git("rev-parse", "HEAD") == head and git("rev-parse", "HEAD^{tree}") == tree
    assert git("ls-remote", "origin", "refs/heads/" + BRANCH).split() == [
        head,
        "refs/heads/" + BRANCH,
    ]
    assert git("status", "--porcelain") == ""
    assert (
        git("rev-parse", "HEAD", root=PARENT) == BASE
        and git("status", "--porcelain", root=PARENT) == ""
    )
    stages = [json.loads(x) for x in (D / "STAGES156.jsonl").read_text().splitlines()]
    drift = [json.loads(x) for x in (D / "DRIFT156.jsonl").read_text().splitlines()]
    assert [x["stage"] for x in stages] == [x["stage"] for x in drift] == ORDER
    assert all(x["parent_unchanged"] and x["protected_assets"] for x in drift)
    scientific, scientific_id = read(D / "FINAL_RESEARCH156.json")
    harness, harness_id = read(D / "MATHHARNESS156.json")
    assert scientific["actual_candidates"] == len(harness["candidates"]) == 20
    assert scientific["actual_empirical_events"] == 9
    assert (
        scientific["mathharness_sha256"]
        == latest["mathharness_sha"]
        == harness_id["sha256"]
    )
    assert abs(sum(scientific["final_weights"].values()) - 1.0) < 1e-12
    assert identity(D / "RESULTS156.json")["sha256"] == scientific["results_sha256"]
    assert (
        identity(D / "MUTATION_CLOSE156.json")["sha256"]
        == scientific["mutation_sha256"]
    )
    manifest, manifest_id = read(EXTERNAL / latest["manifest"])
    assert manifest_id["sha256"] == latest["manifest_sha"]
    readback, readback_id = read(EXTERNAL / "READBACK-C10.json")
    assert readback["status"] == "implementation_verified"
    assert readback["head"] == head and readback["tree"] == tree
    assert readback["manifest_sha256"] == latest["manifest_sha"]
    assert readback["backup_directory_used"] == str(EXTERNAL)
    assert (
        readback["data_paths_restored"]
        == readback["post_probe_all_restored_files_verified"]
        == len(manifest["data"])
    )
    assert (
        readback["native_restore_probe"]["status"]
        == readback["external_restore_probe"]["status"]
        == "implementation_verified"
    )
    assert len(readback["historical_manifest_identities"]) == 20
    hot_cleanup, hot_cleanup_id = read(
        only("hot_operations156/CLEANUP-C10-*/RESULT.json")
    )
    assert (
        hot_cleanup["status"] == "verified_duplicates_removed"
        and hot_cleanup["head"] == head
    )
    assert hot_cleanup["readback_sha256"] == readback_id["sha256"]
    assert set(hot_cleanup["removed_paths"]) == {str(HOT), str(HOTOPS)}
    assert not HOT.exists() and not HOTOPS.exists()
    archive_cleanup, archive_cleanup_id = read(
        only("supplemental_readiness_cleanup156/C10-*/AFTER_DELETE.json")
    )
    assert archive_cleanup["status"] == "verified_supplemental_archive_removed"
    archive = OPS / "readiness_snapshot/C06_READINESS156.tar.gz"
    assert archive_cleanup["removed_paths"] == [str(archive)] and not archive.exists()
    partial_cleanup, partial_cleanup_id = read(
        OPS / "INTERRUPTED_PARTIAL_CLEANUP156.json"
    )
    assert partial_cleanup["status"] == "verified_interrupted_duplicate_removed"
    assert (
        partial_cleanup["head"] == head
        and partial_cleanup["readback_sha256"] == readback_id["sha256"]
    )
    assert len(partial_cleanup["removed_paths"]) == 1
    assert all(not Path(p).exists() for p in partial_cleanup["removed_paths"])
    ci, ci_id = read(OPS / "CI_FINAL_OBSERVATION156.json")
    assert ci["commit"] == head and ci["all_observed_jobs_completed"] is True
    assert ci["all_ci_green"] is False or ci["all_ci_green"] is True
    evidence_dir = EXTERNAL / "closure_evidence156"
    assert not evidence_dir.exists()
    evidence_dir.mkdir()
    sync_dir(EXTERNAL)
    evidence = {}
    sources = [
        Path(__file__),
        OPS / "CI_FINAL_OBSERVATION156.json",
        OPS / "C10_CHECKPOINT_DISPATCH.json",
        OPS / "C10_CHECKPOINT.log",
        OPS / "C06_MIRROR_INTERRUPT156.json",
        OPS / "C06_POST_INTERRUPT_PARTIALS156.json",
    ]
    sources += sorted((OPS / "ci_final156").glob("*"))
    sources.append(OPS / "INTERRUPTED_PARTIAL_CLEANUP156.json")
    for source in sources:
        source_id = identity(source)
        target = evidence_dir / source.name
        assert not target.exists()
        target_id = create(target, source.read_bytes())
        assert (
            identity(source) == source_id and target_id["sha256"] == source_id["sha256"]
        )
        evidence[source.name] = dict(source=source_id, external=target_id)
    assert identity(publication_path) == publication_identity
    value = dict(
        schema="origin156_final_operational_closure/v1",
        status="twenty_stages_published_external_restore_verified_duplicates_removed",
        observed_unix_ns=time.time_ns(),
        user_date="2026-12-05",
        user_timezone="Asia/Seoul",
        branch=BRANCH,
        head=head,
        tree=tree,
        parent=BASE,
        git_remote_head_verified=True,
        git_worktree_clean=True,
        parent_worktree_unchanged=True,
        publication=publication_identity,
        publication_stages=20,
        stage_order=ORDER,
        drift_watchdog_stages=20,
        scientific_closure=scientific_id,
        science=scientific["declaration"],
        claims=scientific["claims"],
        final_weights=scientific["final_weights"],
        manifest=manifest_id,
        readback=readback_id,
        restored=dict(
            cas_objects=readback["cas_objects_checked"],
            historical_only_objects=readback["historical_only_cas_objects_verified"],
            paths=readback["data_paths_restored"],
            historical_union_unique_bytes=readback["historical_union_unique_bytes"],
            elapsed_s=readback["elapsed_s"],
            native_status=readback["native_restore_probe"]["status"],
            external_status=readback["external_restore_probe"]["status"],
            environment_scope=readback["environment_scope"],
        ),
        duplicate_cleanup=dict(
            hot=hot_cleanup_id,
            readiness_archive=archive_cleanup_id,
            interrupted_partial=partial_cleanup_id,
            removed_paths=hot_cleanup["removed_paths"]
            + archive_cleanup["removed_paths"]
            + partial_cleanup["removed_paths"],
        ),
        ci=dict(identity=ci_id, all_ci_green=ci["all_ci_green"], summary=ci["summary"]),
        evidence=evidence,
        no_new_scientific_trials=True,
        closure_is_postcommit_evidence=True,
        cloud_backup_claim=False,
    )
    raw = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode()
    local_id = create(OPS / "FINAL_CLOSURE156.json", raw)
    external_id = create(EXTERNAL / "FINAL_CLOSURE156.json", raw)
    assert local_id["sha256"] == external_id["sha256"]
    print(
        json.dumps(
            dict(
                status=value["status"],
                local=local_id,
                external=external_id,
                head=head,
                all_ci_green=ci["all_ci_green"],
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
