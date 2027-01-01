#!/usr/bin/env python3
"""Closed-writer scientific phase checkpoint; does not admit a research stage."""

from pathlib import Path
import datetime, json, shutil, subprocess, sys, time
import common158 as c


def checkpoint(phase, note, receipt_path):
    start = time.process_time()
    publications = c.rows(c.BACKUP / "PHASE_PUBLICATION158.jsonl")
    assert phase not in [x["phase"] for x in publications], "phase already published"
    receipt = Path(receipt_path)
    assert receipt.is_file() and receipt.resolve().is_relative_to(c.RUN)
    # The caller must have closed and waited every phase writer before entry.
    anchors = c.anchor_check()
    records = c.rows(c.D / "PHASES158.jsonl")
    completed = [x["stage"] for x in c.rows(c.BACKUP / "PUBLICATION158.jsonl")]
    stage_scope = (
        "R01-R10 and C01-C10 completed; post-stage restoration/attestation, not an additional R/C stage"
        if completed == c.ORDER
        else "C07 in progress; phase is not a completed additional R/C stage"
    )
    record = dict(
        phase=phase,
        note=note,
        receipt=dict(path=str(receipt), sha256=c.sha(receipt)),
        science_stage=stage_scope,
        original_mission="root decision quality per whole paid compute; ordinary interior PUCT",
        P2="separate unpromoted Gomoku7 criterion",
        anchors=anchors,
    )
    if records and records[-1]["phase"] == phase:
        assert records[-1] == record
    else:
        c.append(c.D / "PHASES158.jsonl", record)
    if (c.BACKUP / "PHASE_PUBLICATION158.jsonl").exists():
        shutil.copyfile(
            c.BACKUP / "PHASE_PUBLICATION158.jsonl", c.D / "PHASE_PUBLICATION158.jsonl"
        )
    title = "research(origin158 " + phase + "): " + note[:85]
    if c.git("log", "-1", "--format=%s") != title:
        c.git("add", "--", str(c.D.relative_to(c.ROOT)))
        c.git("diff", "--cached", "--check")
        c.git("commit", "-m", title)
    head = c.git("rev-parse", "HEAD")
    tree = c.git("rev-parse", "HEAD^{tree}")
    bundle = c.BACKUP / (phase + "-" + head[:12] + ".bundle")
    if not bundle.exists():
        c.git("bundle", "create", str(bundle), "HEAD", "^" + c.PARENT)
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=c.ROOT,
        capture_output=True,
        check=True,
    )
    raw, readback = c.snapshot_raw()
    value = dict(
        schema="origin158_phase_backup/v1",
        phase=phase,
        head=head,
        tree=tree,
        parent=c.read(c.BACKUP / "BASE158.json"),
        bundle=bundle.name,
        bundle_sha256=c.sha(bundle),
        raw_files=raw,
        readback=readback,
        stores={
            "origin158": str(c.BACKUP / "objects"),
            "parent157": str(c.PARENT_BACKUP / "objects"),
        },
        phase_record=record,
        closed_writer_boundary_required=True,
    )
    manifest = c.BACKUP / ("MANIFEST-" + phase + ".json")
    c.write(manifest, value)
    c.sync_directory(c.BACKUP)
    assert c.read(manifest) == value
    c.git("push", "origin", "HEAD:refs/heads/" + c.BRANCH)
    assert c.git("ls-remote", "origin", "refs/heads/" + c.BRANCH).split()[0] == head
    removed = []
    for prior in c.rows(c.BACKUP / "PUBLICATION158.jsonl") + publications:
        old = c.BACKUP / prior["bundle"]
        if not old.exists():
            continue
        assert c.sha(old) == prior["bundle_sha256"]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", prior["head"], head],
            cwd=c.ROOT,
            check=True,
        )
        old.unlink()
        removed.append(old.name)
    result = dict(
        phase=phase,
        head=head,
        tree=tree,
        remote_verified=head,
        bundle=bundle.name,
        bundle_sha256=value["bundle_sha256"],
        manifest=manifest.name,
        manifest_sha256=c.sha(manifest),
        raw_files=len(raw),
        raw_bytes=sum(v["bytes"] for v in raw.values()),
        readback=readback,
        removed_duplicate_cumulative_bundles=removed,
        parent_cpu_seconds=time.process_time() - start,
    )
    c.append(c.BACKUP / "PHASE_PUBLICATION158.jsonl", result)
    c.sync_directory(c.BACKUP)
    print("PHASE_CHECKPOINT158", json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    checkpoint(sys.argv[1], sys.argv[2], sys.argv[3])
