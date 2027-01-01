#!/usr/bin/env python3
"""Remove only verified HOT/OPS duplicates after external C10 full restore.

Run with Python -B, stdout/stderr outside HOT/OPS, and explicit writer quiescence.
All phase logs, STATE and failed-attempt files in OPS are archived before removal.
"""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import stat
import time

import hot_backup156 as H

ADAPTER_SHA = "78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac"
HOT, OPS, EXTERNAL, LOGICAL = H.HOT, H.OPS, H.EXTERNAL, H.LOGICAL


def scan_tree(root):
    H.need(
        root.is_dir() and not root.is_symlink() and root.resolve() == root,
        "cleanup source must be its exact real directory",
    )
    files, directories = {}, {"": (root.stat().st_dev, root.stat().st_ino)}
    for base, dirs, names in os.walk(root, followlinks=False):
        for name in dirs:
            p = Path(base) / name
            H.need(not p.is_symlink(), "directory symlink rejected")
            s = p.lstat()
            H.need(stat.S_ISDIR(s.st_mode), "non-directory entry")
            directories[str(p.relative_to(root))] = (s.st_dev, s.st_ino)
        for name in names:
            p = Path(base) / name
            rel = str(p.relative_to(root))
            H.safe(rel)
            files[rel] = H.stamp(p)
    return dict(files=files, directories=directories)


def process_references(roots):
    """Observable same-UID users; protected processes remain a stated limitation."""
    matches, unreadable = [], []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            comm = (proc / "comm").read_text().strip()
        except OSError:
            continue
        found, denied = set(), False
        try:
            argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            for root in roots:
                if any(str(root) in arg for arg in argv):
                    found.add(("command", str(root)))
        except OSError:
            denied = True
        for field in ("cwd", "exe"):
            try:
                target = os.readlink(proc / field)
                for root in roots:
                    if target == str(root) or target.startswith(str(root) + "/"):
                        found.add((field, target))
            except OSError:
                denied = True
        try:
            for fd in (proc / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                for root in roots:
                    if target == str(root) or target.startswith(str(root) + "/"):
                        found.add(("fd", target))
            for line in (proc / "maps").read_text().splitlines():
                pieces = line.split(None, 5)
                if len(pieces) == 6:
                    for root in roots:
                        if pieces[5] == str(root) or pieces[5].startswith(
                            str(root) + "/"
                        ):
                            found.add(("map", pieces[5]))
        except OSError:
            denied = True
        if found:
            matches.append(
                dict(pid=int(proc.name), comm=comm, references=sorted(found))
            )
        if denied and proc.exists():
            unreadable.append(dict(pid=int(proc.name), comm=comm))
    return dict(
        observed_users=matches,
        protected_or_unreadable_processes=unreadable,
        complete_process_census=False,
        root_controlled_writers_quiescent_acknowledged=True,
    )


def check_readback(package, readback, external):
    rows, latest = package["rows"], package["latest"]
    H.need(
        [r["stage"] for r in rows]
        == [f"{c}{n:02}" for c in ("R", "C") for n in range(1, 11)],
        "requires exactly all20 published stages through C10",
    )
    H.need(
        latest["stage"] == "C10"
        and readback["status"] == "implementation_verified"
        and readback["stage"] == "C10",
        "external full C10 restore has not passed",
    )
    for field in ("head", "tree"):
        H.need(readback[field] == latest[field], "readback commit/tree mismatch")
    H.need(
        readback["manifest_sha256"] == latest["manifest_sha"]
        and readback["bundle_sha256"] == latest["bundle_sha"]
        and readback["publication"] == latest,
        "readback publication identity mismatch",
    )
    H.need(
        Path(readback["backup_directory_used"]).resolve() == external.resolve(),
        "readback was not performed against the external backup",
    )
    current = set(package["manifests"]["C10"]["data"].values())
    union = set(package["sizes"])
    H.need(
        readback["cas_objects_checked"] == len(union)
        and readback["current_unique_cas_objects"] == len(current)
        and readback["historical_only_cas_objects_verified"] == len(union - current),
        "readback CAS coverage mismatch",
    )
    H.need(
        readback["historical_union_unique_bytes"] == sum(package["sizes"].values()),
        "readback CAS byte coverage mismatch",
    )
    H.need(
        readback["data_paths_restored"]
        == readback["data_file_modes_and_sizes_verified"]
        == latest["data_files"],
        "readback current data/mode coverage mismatch",
    )
    H.need(
        readback["mathharness_sha256"] == latest["mathharness_sha"],
        "readback harness mismatch",
    )
    identities = readback["historical_manifest_identities"]
    expected = [
        (
            r["stage"],
            r["manifest"],
            r["manifest_sha"],
            r["data_files"],
            len(set(package["manifests"][r["stage"]]["data"].values())),
        )
        for r in rows
    ]
    observed = [
        (
            x["stage"],
            x["manifest"],
            x["manifest_sha256"],
            x["data_paths"],
            x["unique_cas_references"],
        )
        for x in identities
    ]
    H.need(observed == expected, "readback historical manifest identities differ")
    H.need(
        readback["native_restore_probe"]["status"] == "implementation_verified"
        and readback["native_restore_probe"]["returncode"] == 0
        and readback["external_restore_probe"]["status"] == "implementation_verified"
        and readback["external_restore_probe"]["exit_code"] == 0,
        "readback runtime probes did not pass",
    )


def purge_exact(root, snapshot):
    H.need(root in (HOT, OPS), "refusing deletion outside the two fixed HOT paths")
    H.need(scan_tree(root) == snapshot, "duplicate changed before deletion")
    for rel, expected in snapshot["files"].items():
        path = root / rel
        H.need(H.stamp(path) == expected, "duplicate file changed during deletion")
        path.unlink()
    for rel, identity in sorted(
        snapshot["directories"].items(),
        key=lambda x: len(Path(x[0]).parts),
        reverse=True,
    ):
        path = root / rel
        H.need(
            not path.is_symlink()
            and (path.stat().st_dev, path.stat().st_ino) == identity,
            "duplicate directory identity changed",
        )
        path.rmdir()


def cleanup():
    H.need(
        H.stable_sha(Path(H.__file__))[0] == ADAPTER_SHA,
        "reviewed HOT adapter source changed",
    )
    H.need(
        LOGICAL == EXTERNAL
        and EXTERNAL.resolve() == EXTERNAL
        and EXTERNAL.is_dir()
        and not EXTERNAL.is_symlink(),
        "external alias or non-real directory forbidden",
    )
    directory_before = (EXTERNAL.stat().st_dev, EXTERNAL.stat().st_ino)
    external = H.package(EXTERNAL)
    readback_path = EXTERNAL / "READBACK-C10.json"
    readback_sha, _ = H.stable_sha(readback_path)
    readback = H.read_json_verified(readback_path, readback_sha)
    check_readback(external, readback, EXTERNAL)
    state = H.read_json_verified(OPS / "STATE156.json")
    bootstrap = state["bootstrap"]
    H.need(
        state["schema"] == H.SOURCE_SCHEMA
        and state["base"] == H.BASE
        and state["expected_common_sha256"] == H.COMMON_SHA
        and state["adapter_sha256"] == ADAPTER_SHA,
        "cleanup source/base binding mismatch",
    )
    H.need(
        state["external_directory_identity"]
        == dict(
            path=str(EXTERNAL), device=directory_before[0], inode=directory_before[1]
        ),
        "external directory differs from completed mirror STATE",
    )
    H.need(
        bootstrap["stage"] == "R10"
        and all(bootstrap[key] == value for key, value in H.BOOTSTRAP.items())
        and all(
            external["rows"][9][key] == bootstrap[key]
            for key in ("stage", "head", "tree", "manifest_sha", "bundle_sha")
        )
        and state["bootstrap_publication_text"]
        == "".join(state["external_publication_text"].splitlines(keepends=True)[:10])
        and hashlib.sha256(state["bootstrap_publication_text"].encode()).hexdigest()
        == bootstrap["publication_sha256"],
        "R10 bootstrap provenance differs",
    )
    H.need(
        state["hot_path"] == str(HOT)
        and state["external_path"] == str(EXTERNAL)
        and state["last_external_stage"] == "C10"
        and state["external_publication_text"] == external["publication_text"]
        and state["external_publication_sha"] == external["publication_sha"],
        "completed C10 mirror STATE mismatch",
    )
    H.need(
        set(state["external_cas_stats"]) == set(external["sizes"]),
        "mirror STATE CAS coverage differs",
    )
    before_users = process_references((HOT, OPS))
    H.need(
        not before_users["observed_users"],
        "HOT/OPS still has active readers/writers; log cleanup externally",
    )
    hot_snapshot, ops_snapshot = scan_tree(HOT), scan_tree(OPS)
    cas_paths = {"objects/" + digest for digest in external["sizes"]}
    H.need(
        {p for p in hot_snapshot["files"] if p.startswith("objects/")} == cas_paths,
        "extra or missing HOT CAS object; do not discard it",
    )
    hot_identity, counts = {}, collections.Counter()
    for rel, before in hot_snapshot["files"].items():
        source = HOT / rel
        digest, current = H.stable_sha(source)
        H.need(
            current == before and before["nlink"] == 1,
            "HOT file changed or is not independent",
        )
        if rel.startswith("objects/"):
            expected = rel.split("/")[1]
            H.need(
                digest == expected and before["bytes"] == external["sizes"][expected],
                "HOT CAS full hash/size mismatch",
            )
            H.need(
                H.stamp(EXTERNAL / rel) == state["external_cas_stats"][expected],
                "external CAS changed since successful C10 mirror/full restore",
            )
            counts["HOT_CAS_fully_hashed"] += 1
        else:
            other_digest, other_stat = H.stable_sha(EXTERNAL / rel)
            H.need(
                other_digest == digest and other_stat["bytes"] == before["bytes"],
                "HOT metadata is not duplicated externally",
            )
            counts["HOT_nonobject_files_byte_matched"] += 1
        hot_identity[rel] = dict(sha256=digest, bytes=before["bytes"])
    H.need(scan_tree(HOT) == hot_snapshot, "HOT changed during validation")
    audit = EXTERNAL / "hot_operations156" / ("CLEANUP-C10-" + str(time.time_ns()))
    archive = audit / "ops"
    archive.mkdir(parents=True, exist_ok=False)
    ops_identity = {}
    for rel, before in ops_snapshot["files"].items():
        digest, current = H.stable_sha(OPS / rel)
        H.need(current == before, "OPS writer changed a file before archive")
        H.copy_verified(OPS / rel, archive / rel, digest, before["bytes"])
        ops_identity[rel] = dict(sha256=digest, bytes=before["bytes"])
    for rel in ops_snapshot["directories"]:
        (archive / rel).mkdir(parents=True, exist_ok=True)
    H.need(
        scan_tree(OPS) == ops_snapshot,
        "OPS changed during archive; writer not quiescent",
    )
    H.need(
        set(scan_tree(archive)["files"]) == set(ops_snapshot["files"]),
        "OPS archive path set differs",
    )
    for rel, expected in ops_identity.items():
        actual, info = H.stable_sha(archive / rel)
        H.need(
            actual == expected["sha256"] and info["bytes"] == expected["bytes"],
            "OPS archive readback differs",
        )
    counts["OPS_files_archived_and_hashed"] = len(ops_identity)
    H.write_json(audit / "HOT_FILE_IDENTITIES.json", hot_identity)
    H.write_json(audit / "OPS_FILE_IDENTITIES.json", ops_identity)
    final_users = process_references((HOT, OPS))
    H.need(not final_users["observed_users"], "HOT/OPS became active before deletion")
    H.need(
        H.stable_sha(readback_path)[0] == readback_sha
        and H.stable_sha(EXTERNAL / "PUBLICATION156.jsonl")[0]
        == external["publication_sha"],
        "external readback/publication changed before deletion",
    )
    H.need(
        scan_tree(HOT) == hot_snapshot and scan_tree(OPS) == ops_snapshot,
        "duplicate trees changed before deletion",
    )
    latest = external["latest"]
    receipt = dict(
        schema="origin156_verified_HOT_duplicate_cleanup/v1",
        status="verified_before_deletion",
        head=latest["head"],
        tree=latest["tree"],
        manifest_sha256=latest["manifest_sha"],
        readback_sha256=readback_sha,
        publication_sha256=external["publication_sha"],
        publication_stages=20,
        requested_removed_paths=[str(HOT), str(OPS)],
        removed_paths=[],
        archived_ops_directory=str(archive),
        verification_counts=dict(counts),
        source_sha256=H.stable_sha(Path(__file__))[0],
        adapter_sha256=ADAPTER_SHA,
        HOT_file_inventory_sha256=H.stable_sha(audit / "HOT_FILE_IDENTITIES.json")[0],
        OPS_file_inventory_sha256=H.stable_sha(audit / "OPS_FILE_IDENTITIES.json")[0],
        process_check_before=before_users,
        process_check_before_delete=final_users,
        external_CAS_verification_scope="Successful full external C10 restore, with each external CAS stat unchanged from completed mirror STATE; this cleanup hashes every HOT CAS fully.",
        protected_scope=dict(
            no_writes_to=[
                "scientific RUN",
                "parent155 backup/worktree",
                "Git worktree source",
            ],
            full_protected_tree_byte_audit_performed=False,
            external_directory_identity_checked=True,
            external_alias_used=False,
        ),
        cloud_sync_claim=False,
        started_unix_ns=time.time_ns(),
    )
    H.write_json(audit / "BEFORE_DELETE.json", receipt)
    try:
        purge_exact(HOT, hot_snapshot)
        receipt["removed_paths"].append(str(HOT))
        purge_exact(OPS, ops_snapshot)
        receipt["removed_paths"].append(str(OPS))
        H.need(
            not EXTERNAL.is_symlink()
            and EXTERNAL.resolve() == EXTERNAL
            and (EXTERNAL.stat().st_dev, EXTERNAL.stat().st_ino) == directory_before,
            "protected external directory changed",
        )
        receipt.update(
            status="verified_duplicates_removed",
            completed_unix_ns=time.time_ns(),
            root_free_after=os.statvfs(HOT.parent).f_bavail
            * os.statvfs(HOT.parent).f_frsize,
        )
    except BaseException as error:
        receipt.update(
            status="cleanup_failed_verified_archive_retained",
            error=repr(error),
            failed_unix_ns=time.time_ns(),
        )
        H.write_json(audit / "RESULT.json", receipt)
        raise
    H.write_json(audit / "RESULT.json", receipt)
    print(
        json.dumps(
            dict(
                status=receipt["status"],
                receipt=str(audit / "RESULT.json"),
                head=latest["head"],
                removed_paths=receipt["removed_paths"],
            )
        ),
        flush=True,
    )
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument(
        "--quiescent",
        action="store_true",
        help="Root confirms controlled checkpoint/restore/log writers have exited",
    )
    args = ap.parse_args()
    if not args.execute or not args.quiescent:
        ap.error(
            "requires explicit root go, --execute and --quiescent after successful external C10 restore"
        )
    cleanup()


if __name__ == "__main__":
    main()
