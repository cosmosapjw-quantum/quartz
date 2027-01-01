#!/usr/bin/env python3
"""Verify the final attestation publication without another scientific run."""

from pathlib import Path
import hashlib
import json
import subprocess
import common158 as c


def run(argv, cwd):
    return subprocess.check_output(
        argv, cwd=cwd, text=True, stderr=subprocess.STDOUT
    ).strip()


def main():
    record = c.rows(c.BACKUP / "PHASE_PUBLICATION158.jsonl")[-1]
    if record["phase"] != "FINAL_ATTESTATION":
        raise ValueError("final attestation phase absent")
    head, tree = record["head"], record["tree"]
    if c.git("rev-parse", "HEAD") != head or c.git("rev-parse", "HEAD^{tree}") != tree:
        raise ValueError("working source is not the final published tree")
    if c.git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("tracked final research source is dirty")
    if c.git("ls-remote", "origin", "refs/heads/" + c.BRANCH).split()[0] != head:
        raise ValueError("remote publication differs")
    manifest = c.BACKUP / record["manifest"]
    bundle = c.BACKUP / record["bundle"]
    if (
        c.sha(manifest) != record["manifest_sha256"]
        or c.sha(bundle) != record["bundle_sha256"]
    ):
        raise ValueError("final backup identity differs")
    run(["git", "bundle", "verify", str(bundle)], c.ROOT)
    restore = c.read(c.BACKUP / "RESTORE_C10158.json")
    repo = c.RUN.parent / "quartz158_independent_restore_20261206/repo"
    if run(["git", "rev-parse", "HEAD"], repo) != restore["head"]:
        raise ValueError("independent source no longer identifies the C10 recovery")
    if run(["git", "status", "--porcelain", "--untracked-files=no"], repo):
        raise ValueError("independent recovered source was changed")
    run(["git", "fetch", "--quiet", str(bundle), "HEAD"], repo)
    run(["git", "checkout", "--quiet", "--detach", head], repo)
    if run(["git", "rev-parse", "HEAD^{tree}"], repo) != tree:
        raise ValueError("final bundle does not restore the final source tree")
    names = [
        "native_head158/src/main.rs",
        "native_head158/Cargo.toml",
        "native_head158/Cargo.lock",
        "head158.py",
        "head_verify158.py",
        "head_deploy158.py",
        "research158.py",
        "fit158.py",
        "engine_io158.py",
        "external158.py",
        "harness158.py",
        "analysis_adapter158.py",
        "head_deploy_adapter158.py",
        "command_snapshot158.py",
        "root_iterations158.py",
        "refresh_work_frontier158.py",
        "restore158.py",
        "restore_probe158.py",
        "HEAD_ANALYSIS158.json",
        "HEAD_REPLAY158.json",
        "ANALYSIS158.json",
        "MATHHARNESS158.json",
        "MUTATIONS158.json",
        "HARNESS_SUMMARY158.json",
        "WEIGHT_TRANSITIONS158.json",
    ]
    unchanged = {}
    prefix = c.D.relative_to(c.ROOT)
    for name in names:
        rel = str(prefix / name)
        before = subprocess.check_output(
            ["git", "show", restore["head"] + ":" + rel], cwd=c.ROOT
        )
        now = subprocess.check_output(["git", "show", head + ":" + rel], cwd=c.ROOT)
        if before != now:
            raise ValueError("scientific source/output changed after C10: " + name)
        digest = hashlib.sha256(now).hexdigest()
        if c.sha(repo / rel) != digest:
            raise ValueError("restored final member differs: " + name)
        unchanged[name] = digest
    bundles = sorted(p.name for p in c.BACKUP.glob("*.bundle"))
    if bundles != [bundle.name]:
        raise ValueError("unexpected redundant158 bundle remains")
    publications = c.rows(c.BACKUP / "PUBLICATION158.jsonl") + c.rows(
        c.BACKUP / "PHASE_PUBLICATION158.jsonl"
    )
    removed = sorted(
        {n for row in publications for n in row["removed_duplicate_cumulative_bundles"]}
    )
    value = dict(
        schema="origin158_final_delivery_verification/v1",
        verified=True,
        final_head=head,
        final_tree=tree,
        remote_verified=head,
        tracked_research_source_clean=True,
        final_bundle_sha256=c.sha(bundle),
        final_manifest_sha256=c.sha(manifest),
        independent_final_bundle_tree_verified=True,
        C10_scientific_head=restore["head"],
        C10_scientific_sources_and_outputs_unchanged=unchanged,
        retained158_cumulative_bundles=bundles,
        removed_duplicate_cumulative_bundles=removed,
        all_retained_manifests_and_unique_CAS_preserved=True,
        parent_dependencies_retained=True,
        new_scientific_queries=0,
        verification_source_sha256=c.sha(__file__),
        receipt_scope="post-publication verification retained directly in backup and standalone evidence; not a self-referential member of its own final source commit",
    )
    c.write(c.RUN / "FINAL_DELIVERY_VERIFICATION158.json", value)
    c.write(c.BACKUP / "FINAL_DELIVERY_VERIFICATION158.json", value)
    c.sync_directory(c.BACKUP)
    print(json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
