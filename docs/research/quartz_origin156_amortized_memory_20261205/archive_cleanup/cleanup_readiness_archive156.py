#!/usr/bin/env python3
"""Delete only the pinned supplemental readiness tar after verified external C10.

Run after scientific/storage writers exit, with Python -B --execute --quiescent.
The archive's member bytes/modes remain reconstructable from the committed
projection and restored carriers; the compressed container is a separate identity.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hot_backup156 as H
import cleanup_hot_backup156 as C

ADAPTER_SHA = "78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac"
CHECKER_SHA = "5c45d96bc731976878da80e1be86d07523be37e9f43e1f83e750dc2e063cfa26"
FIXED_ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
FIXED_EXTERNAL = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"
)
OPS = FIXED_ROOT.parent / "quartz_origin156_operations_20261205"
ARCHIVE = OPS / "readiness_snapshot/C06_READINESS156.tar.gz"
ARCHIVE_SHA = "ef6ca9af59e7c81372298245de254233b23a0a10196243592f2f2ebfb423ce5a"
ARCHIVE_BYTES = 596493846
MEMBER_COUNT = 10184


def directory(path):
    H.need(
        path.is_dir() and not path.is_symlink() and path.resolve() == path,
        "requires exact real directory: " + str(path),
    )
    s = path.stat()
    return dict(path=str(path), device=s.st_dev, inode=s.st_ino)


def fixed_sources():
    H.need(
        H.ROOT == FIXED_ROOT
        and H.EXTERNAL == FIXED_EXTERNAL
        and H.LOGICAL == H.EXTERNAL
        and OPS == FIXED_ROOT.parent / "quartz_origin156_operations_20261205"
        and ARCHIVE == OPS / "readiness_snapshot/C06_READINESS156.tar.gz"
        and H.BRANCH == "research/quartz-origin156-amortized-memory-20261205"
        and H.D == H.ROOT / "docs/research/quartz_origin156_amortized_memory_20261205",
        "fixed paths/ref differ",
    )
    H.need(
        H.stable_sha(Path(H.__file__))[0] == ADAPTER_SHA
        and H.stable_sha(Path(C.__file__))[0] == CHECKER_SHA,
        "reviewed adapter/readback checker source changed",
    )
    H.need(
        H.stable_sha(H.D / "common156.py")[0] == H.COMMON_SHA,
        "common156 source pin changed",
    )


def committed_json(path, head):
    rel = str(H.safe(str(path.relative_to(H.ROOT))))
    digest, before = H.stable_sha(path)
    raw = subprocess.check_output(
        ["git", "show", head + ":" + rel], cwd=H.ROOT, timeout=180
    )
    H.need(
        hashlib.sha256(raw).hexdigest() == digest and H.stamp(path) == before,
        "working/committed JSON bytes differ: " + rel,
    )
    return json.loads(raw), dict(
        path=str(path), git_path=rel, head=head, sha256=digest, stat=before
    )


def projection_carriers(projection, snapshot, manifest):
    H.need(
        projection["schema"] == "origin156_readiness_member_projection/v1"
        and projection["status"] == "all_archive_members_byte_verified_in_run_carriers"
        and projection["archive_deleted"] is False,
        "projection is not a completed retained-archive mapping",
    )
    H.need(
        snapshot["schema"] == "origin156_quiescent_readiness_snapshot/v1"
        and snapshot["status"] == "local_full_byte_verified"
        and snapshot["files_verified"] == MEMBER_COUNT,
        "readiness snapshot identity/coverage differs",
    )
    H.need(
        projection["archive_path"] == snapshot["archive"] == str(ARCHIVE)
        and projection["archive_sha256"] == snapshot["archive_sha256"] == ARCHIVE_SHA
        and projection["archive_bytes"] == snapshot["archive_bytes"] == ARCHIVE_BYTES,
        "pinned readiness archive identity differs",
    )
    members = projection["members"]
    H.need(
        len(members) == MEMBER_COUNT and set(members) == set(snapshot["data"]),
        "readiness member coverage differs",
    )
    carriers = {}
    for member, row in members.items():
        path = H.safe(member)
        expected = snapshot["data"][member]
        digest = row["sha256"]
        carrier = str(H.safe(row["carrier"]))
        H.need(
            len(path.parts) >= 2
            and path.parts[0] in ("run", "sources", "native")
            and isinstance(digest, str)
            and re.fullmatch("[0-9a-f]{64}", digest),
            "invalid readiness member/digest",
        )
        intended = (
            str(Path(*path.parts[1:]))
            if path.parts[0] == "run"
            else "verification156/readiness_snapshot/objects/" + digest
        )
        H.need(
            carrier == intended
            and row["sha256"] == expected["sha256"]
            and row["bytes"] == expected["bytes"]
            and type(row["bytes"]) is int
            and row["bytes"] >= 0
            and type(row["original_mode"]) is int
            and 0 <= row["original_mode"] <= 0o7777
            and row["original_mode"] == expected["mode"],
            "readiness projection mapping/bytes/original mode differs",
        )
        H.need(
            manifest["data"].get(carrier) == digest,
            "readiness carrier absent or changed in C10 manifest",
        )
        meta = manifest["data_meta"][carrier]
        H.need(
            meta["bytes"] == row["bytes"]
            and type(meta["mode"]) is int
            and 0 <= meta["mode"] <= 0o7777
            and meta["restore_type"] == "regular_file_from_verified_bytes",
            "C10 carrier byte/mode metadata differs",
        )
        current = dict(sha256=digest, bytes=row["bytes"], carrier_mode=meta["mode"])
        H.need(
            carriers.get(carrier, current) == current, "carrier alias identity conflict"
        )
        carriers[carrier] = (
            current  # original member modes stay in the committed projection.
        )
    return carriers


def quiescence():
    result = C.process_references((ARCHIVE, H.EXTERNAL))
    H.need(
        not result["observed_users"],
        "archive/external users still active; wait for controlled writers to exit",
    )
    return result


def validate():
    fixed_sources()
    dirs = {
        str(p): directory(p)
        for p in (H.ROOT, H.D, OPS, ARCHIVE.parent, H.EXTERNAL, H.EXTERNAL / "objects")
    }
    H.need(
        dirs[str(OPS)]["device"] != dirs[str(H.EXTERNAL)]["device"],
        "receipt copies must use independent devices",
    )
    package = H.package(H.EXTERNAL)
    latest = package["latest"]
    manifest = package["manifests"].get("C10")
    readback_path = H.EXTERNAL / "READBACK-C10.json"
    readback_sha, readback_stat = H.stable_sha(readback_path)
    readback = H.read_json_verified(readback_path, readback_sha)
    C.check_readback(package, readback, H.EXTERNAL)
    H.need(
        readback["post_probe_all_restored_files_verified"] == latest["data_files"],
        "post-probe full restored file verification incomplete",
    )
    H.verify_remote(latest)
    projection, projection_id = committed_json(
        H.D / "READINESS_PROJECTION156.json", latest["head"]
    )
    snapshot, snapshot_id = committed_json(
        H.D / "C06_READINESS_SNAPSHOT156.json", latest["head"]
    )
    H.need(
        projection["snapshot_index_sha256"] == snapshot_id["sha256"],
        "projection/snapshot byte identity differs",
    )
    carriers = projection_carriers(projection, snapshot, manifest)
    checked = {}
    for row in carriers.values():
        digest = row["sha256"]
        H.need(
            package["sizes"].get(digest) == row["bytes"],
            "carrier absent from fully restored historical CAS coverage",
        )
        if digest not in checked:
            path = H.EXTERNAL / "objects" / digest
            actual, info = H.stable_sha(path)
            H.need(
                actual == digest and info["bytes"] == row["bytes"],
                "current external carrier CAS SHA/size mismatch",
            )
            checked[digest] = dict(
                path=str(path), sha256=digest, bytes=info["bytes"], stat=info
            )
    archive_sha, archive_stat = H.stable_sha(ARCHIVE)
    H.need(
        archive_sha == ARCHIVE_SHA and archive_stat["bytes"] == ARCHIVE_BYTES,
        "current archive SHA/size mismatch",
    )
    return dict(
        schema="origin156_readiness_archive_cleanup_evidence/v1",
        latest=latest,
        publication_sha256=package["publication_sha"],
        directories=dirs,
        projection=projection_id,
        snapshot=snapshot_id,
        carrier_count=len(carriers),
        members=MEMBER_COUNT,
        carriers=carriers,
        fresh_CAS=checked,
        restored_historical_CAS_count=readback["cas_objects_checked"],
        readback=dict(path=str(readback_path), sha256=readback_sha, stat=readback_stat),
        archive=dict(
            path=str(ARCHIVE),
            sha256=archive_sha,
            bytes=ARCHIVE_BYTES,
            stat=archive_stat,
        ),
        mode_scope="Original member modes are preserved in committed projection; carrier_mode is actual C10 restore mode, not required to equal original_mode",
        container_scope="Only supplemental compressed container removed; exact original member bytes and original modes remain reconstructable",
    )


def fsync_directory(path):
    directory(path)
    before = path.stat()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        opened = os.fstat(fd)
        H.need(
            (opened.st_dev, opened.st_ino) == (before.st_dev, before.st_ino),
            "directory changed before fsync",
        )
        os.fsync(fd)  # Unsupported directory fsync is a refusal, never ignored.
    finally:
        os.close(fd)
    after = path.stat()
    H.need(
        (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino),
        "directory changed during fsync",
    )


def fsync_ancestry(path, root):
    H.need(path.is_relative_to(root), "receipt fsync outside its fixed root")
    while True:
        fsync_directory(path)
        if path == root:
            break
        path = path.parent


def create_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    fsync_directory(path.parent)
    return H.stable_sha(path)


def receipt_pair(local, external, value):
    digest, info = create_json(local, value)
    H.copy_verified(local, external, digest, info["bytes"])
    # Persist the file/rename and every new tag/base directory entry through the
    # existing roots before a BEFORE receipt may authorize archive deletion.
    fsync_ancestry(local.parent, OPS)
    fsync_ancestry(external.parent, H.EXTERNAL)
    return dict(
        local_path=str(local),
        external_path=str(external),
        sha256=digest,
        bytes=info["bytes"],
    )


def recheck(evidence):
    fixed_sources()
    H.verify_remote(evidence["latest"])
    for name, identity in evidence["directories"].items():
        H.need(directory(Path(name)) == identity, "verified directory identity changed")
    H.need(
        H.stable_sha(H.EXTERNAL / "PUBLICATION156.jsonl")[0]
        == evidence["publication_sha256"],
        "final publication changed",
    )
    H.need(
        H.stable_sha(H.EXTERNAL / evidence["latest"]["manifest"])[0]
        == evidence["latest"]["manifest_sha"],
        "C10 manifest changed",
    )
    for row in (evidence["projection"], evidence["snapshot"], evidence["readback"]):
        digest, info = H.stable_sha(Path(row["path"]))
        H.need(
            digest == row["sha256"] and info == row["stat"],
            "verified projection/snapshot/readback changed",
        )
    for row in evidence["fresh_CAS"].values():
        H.need(
            H.stamp(Path(row["path"])) == row["stat"],
            "verified external carrier CAS changed before deletion",
        )
    H.need(
        H.stamp(ARCHIVE) == evidence["archive"]["stat"],
        "verified archive changed before deletion",
    )


def cleanup():
    started = time.time_ns()
    evidence = validate()
    users = quiescence()
    tag = "C10-" + str(started)
    local_base, external_base = (
        OPS / "readiness_archive_cleanup156",
        H.EXTERNAL / "supplemental_readiness_cleanup156",
    )
    for base in (local_base, external_base):
        base.mkdir(exist_ok=True)
        directory(base)
    local, external = local_base / tag, external_base / tag
    local.mkdir()
    external.mkdir()
    status = dict(
        schema="origin156_readiness_archive_cleanup/v1",
        status="verified_before_delete",
        started_unix_ns=started,
        source_sha256=H.stable_sha(Path(__file__))[0],
        adapter_sha256=ADAPTER_SHA,
        checker_sha256=CHECKER_SHA,
        process_check=users,
        evidence=evidence,
        exact_delete_target=str(ARCHIVE),
        removed_paths=[],
        scientific_RUN_or_receipts_deleted=False,
    )
    before = None
    try:
        before = receipt_pair(
            local / "BEFORE_DELETE.json", external / "BEFORE_DELETE.json", status
        )
        quiescence()
        recheck(evidence)
        parent = ARCHIVE.parent
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            s = os.fstat(fd)
            expected = evidence["directories"][str(parent)]
            H.need(
                (s.st_dev, s.st_ino) == (expected["device"], expected["inode"]),
                "archive parent directory changed",
            )
            H.need(
                H.stamp(ARCHIVE) == evidence["archive"]["stat"],
                "archive changed at unlink boundary",
            )
            os.unlink(
                ARCHIVE.name, dir_fd=fd
            )  # the sole deletion site; no recursive operation
            status["removed_paths"].append(str(ARCHIVE))
            os.fsync(fd)
        finally:
            os.close(fd)
        H.need(not os.path.lexists(ARCHIVE), "archive path reappeared after deletion")
        status.update(
            status="verified_supplemental_archive_removed",
            completed_unix_ns=time.time_ns(),
            before=before,
        )
        # AFTER is compact: its verified BEFORE receipt retains all evidence.
        after = {
            k: v for k, v in status.items() if k not in ("evidence", "process_check")
        }
        pair = receipt_pair(
            local / "AFTER_DELETE.json", external / "AFTER_DELETE.json", after
        )
        print(
            json.dumps(
                dict(
                    status=status["status"],
                    removed_paths=status["removed_paths"],
                    after=pair,
                )
            ),
            flush=True,
        )
        return dict(**after, receipt=pair)
    except BaseException as error:
        failure = dict(
            schema=status["schema"],
            status="failed_after_delete"
            if status["removed_paths"]
            else "failed_archive_retained",
            error=repr(error),
            removed_paths=status["removed_paths"],
            before=before,
            archive_path_exists=os.path.lexists(ARCHIVE),
            failed_unix_ns=time.time_ns(),
            no_rollback_or_other_deletion=True,
        )
        # A post-delete external receipt-copy failure cannot undo deletion; this
        # durable local receipt reports that boundary honestly and retains BEFORE.
        create_json(local / "FAILURE.json", failure)
        fsync_ancestry(local, OPS)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--quiescent", action="store_true")
    args = ap.parse_args()
    if not args.execute or not args.quiescent:
        ap.error(
            "requires --execute --quiescent after final external C10 full restore; only the pinned archive is eligible"
        )
    cleanup()


if __name__ == "__main__":
    main()
