#!/usr/bin/env python3
"""Terminal source/publication/backup attestation without commit self-reference."""

from pathlib import Path
import ctypes, datetime, hashlib, json, os, subprocess
import common157 as c


def main():
    order = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
    stages = [json.loads(x) for x in (c.D / "STAGES157.jsonl").read_text().splitlines()]
    pubs = [
        json.loads(x)
        for x in (c.BACKUP / "PUBLICATION157.jsonl").read_text().splitlines()
    ]
    assert [x["stage"] for x in stages] == [x["stage"] for x in pubs] == order
    head = c.git("rev-parse", "HEAD")
    tree = c.git("rev-parse", "HEAD^{tree}")
    assert pubs[-1]["head"] == head and pubs[-1]["tree"] == tree
    remote = c.git("ls-remote", "origin", "refs/heads/" + c.BRANCH).split()[0]
    assert remote == head
    assert c.git("status", "--porcelain=v1") == "", "research tree is dirty"
    historical = []
    for stage, pub in zip(stages, pubs):
        prefix = str(c.D.relative_to(c.ROOT)) + "/"
        document = subprocess.check_output(
            ["git", "show", pub["head"] + ":" + prefix + stage["stage"] + ".md"],
            cwd=c.ROOT,
        )
        assert hashlib.sha256(document).hexdigest() == stage["artifact_sha256"]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", pub["head"], head],
            cwd=c.ROOT,
            check=True,
        )
        assert pub["remote_verified"] == pub["head"]
        assert c.sha(c.BACKUP / pub["manifest"]) == pub["manifest_sha256"]
        historical.append(
            {
                "stage": stage["stage"],
                "head": pub["head"],
                "artifact_sha256": stage["artifact_sha256"],
                "manifest_sha256": pub["manifest_sha256"],
                "backup_verified_and_remote_verified": True,
            }
        )
    latest = c.read(c.BACKUP / pubs[-1]["manifest"])
    assert c.sha(c.BACKUP / latest["bundle"]) == latest["bundle_sha256"]
    bundles = sorted(p.name for p in c.BACKUP.glob("*.bundle"))
    assert bundles == [latest["bundle"]]
    restored = c.read(c.RUN / "RESTORE_C10157.json")
    assert (
        restored["status"] == "completed"
        and restored["head"] == head
        and restored["tree"] == tree
    )
    assert restored["manifest_sha256"] == pubs[-1]["manifest_sha256"]
    assert restored["bundle_sha256"] == latest["bundle_sha256"]
    assert restored["source_script_sha256"] == c.sha(c.D / "restore157.py")
    assert restored["probe_script_sha256"] == c.sha(c.D / "restore_probe157.py")
    assert restored["all_retained_manifest_objects_present"]
    assert restored["probe"]["corrected157"]["scientific_inputs_from_backup_only"]
    assert restored["probe"]["corrected157"]["green_fixture"]["passed"] == 9
    objects = [
        p
        for p in sorted((c.BACKUP / "objects").iterdir())
        if p.is_file() and len(p.name) == 64
    ]
    assert restored["cas_objects_all_readback"] == len(objects)
    inventory = [{"sha256": p.name, "bytes": p.stat().st_size} for p in objects]
    inventory_digest = hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert restored["cas_inventory_sha256"] == inventory_digest
    assert restored["base_archive"] == latest["base"]["sha256"]
    canonical = Path("/home/cosmosapjw/Dropbox/personal_projects/quartz")
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=canonical, text=True
        ).strip()
        == c.BASE
    )
    assert (
        subprocess.check_output(
            ["git", "status", "--porcelain=v1"], cwd=canonical, text=True
        ).strip()
        == ""
    )
    protected = {}
    for name in (
        "quartz_idea_foundry_skeleton.zip",
        "quartz_idea_foundry_skeleton.patch",
    ):
        blob = c.git("hash-object", name)
        assert blob == c.git("rev-parse", c.BASE + ":" + name)
        protected[name] = blob
    anchors = json.loads((c.P156 / "DRIFT156.jsonl").read_text().splitlines()[0])[
        "anchors"
    ]
    for anchor in anchors:
        b = subprocess.check_output(
            ["git", "show", anchor["commit"] + ":" + anchor["path"]], cwd=c.ROOT
        )
        assert hashlib.sha256(b).hexdigest() == anchor["sha256"]
    drift = [json.loads(x) for x in (c.D / "DRIFT157.jsonl").read_text().splitlines()]
    assert [x["stage"] for x in drift] == order
    harness = c.read(c.D / "MATHHARNESS157.json")
    assert len(harness["candidates"]) == 20
    receipt = c.read(c.D / "HARNESS_UPDATE157_C10.json")
    assert (
        receipt["status"] == "completed"
        and receipt["stage"] == "C10"
        and receipt["admission_status"] == "final"
    )
    assert (
        receipt["current_candidates"] == 20
        and receipt["pending_deferred_event_ids"] == []
    )
    assert receipt["artifacts"]["MATHHARNESS157.json"]["sha256"] == c.sha(
        c.D / "MATHHARNESS157.json"
    )
    result = {
        "schema": "origin157_terminal_attestation/v1",
        "status": "completed",
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "date_kst": "2026-12-06",
        "branch": c.BRANCH,
        "head": head,
        "tree": tree,
        "remote_head": remote,
        "stage_count": 20,
        "theory_stages": 10,
        "coding_stages": 10,
        "historical_stages": historical,
        "latest_bundle": latest["bundle"],
        "bundle_sha256": latest["bundle_sha256"],
        "manifest_sha256": pubs[-1]["manifest_sha256"],
        "raw_files": len(latest["raw_files"]),
        "raw_logical_bytes": sum(x["bytes"] for x in latest["raw_files"].values()),
        "cas_objects_fully_readback": len(objects),
        "cas_bytes": sum(p.stat().st_size for p in objects),
        "cas_inventory_sha256": inventory_digest,
        "all_retained_manifest_objects_present": True,
        "required_manifest_objects": restored["required_manifest_objects"],
        "retired_cumulative_bundles": sum(
            len(x["removed_duplicate_cumulative_bundles"]) for x in pubs
        ),
        "only_latest_cumulative_bundle_retained": True,
        "unique_raw_failures_and_base_retained": True,
        "restore_receipt_sha256": c.sha(c.RUN / "RESTORE_C10157.json"),
        "restore_runtime_dependency": restored["runtime_dependency"],
        "corrected_binary_sha256": restored["probe"]["corrected157"]["binary_sha256"],
        "harness_C10_receipt_sha256": c.sha(c.D / "HARNESS_UPDATE157_C10.json"),
        "original_canonical_head": c.BASE,
        "original_canonical_clean": True,
        "research_tree_clean": True,
        "protected_git_blobs": protected,
        "drift_anchor_checks": anchors,
        "drift_rows": len(drift),
        "P2_promotion": False,
        "source_sha256": c.sha(__file__),
        "self_reference_boundary": "terminal audit is outside the already verified Git tree; it binds that exact tree and is independently saved/read back",
    }
    target = c.BACKUP / "FINAL_ATTESTATION157.json"
    c.write(target, result)
    with target.open("rb") as f:
        os.fsync(f.fileno())
    assert c.read(target) == result
    restore_copy = c.BACKUP / "RESTORE_C10157.json"
    payload = (c.RUN / "RESTORE_C10157.json").read_bytes()
    with restore_copy.open("wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    assert c.sha(restore_copy) == result["restore_receipt_sha256"]
    fd = os.open(c.BACKUP, os.O_RDONLY)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.syncfs(fd) != 0:
            raise OSError(
                ctypes.get_errno(), "final backup directory synchronization failed"
            )
    finally:
        os.close(fd)
    assert (
        c.read(target) == result
        and c.sha(restore_copy) == result["restore_receipt_sha256"]
    )
    c.write(c.RUN / "FINAL_ATTESTATION157.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "head",
                    "tree",
                    "stage_count",
                    "raw_files",
                    "cas_objects_fully_readback",
                    "retired_cumulative_bundles",
                    "corrected_binary_sha256",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
