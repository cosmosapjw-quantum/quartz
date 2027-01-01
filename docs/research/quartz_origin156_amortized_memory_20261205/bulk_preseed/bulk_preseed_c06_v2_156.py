#!/usr/bin/env python3
"""Fixed C06 V2 staging: exact published-stat reuse; fresh new/unindexed readback.

Never advances STATE/publication or invokes mirror. Run original mirror C06 only
after this helper exits successfully. Any failure preserves all staged evidence.
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hot_backup156 as H
import cleanup_hot_backup156 as C

ADAPTER_SHA = "78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac"
CHECKER_SHA = "5c45d96bc731976878da80e1be86d07523be37e9f43e1f83e750dc2e063cfa26"
ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
EXTERNAL = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"
)
OPS = ROOT.parent / "quartz_origin156_operations_20261205"
C06 = dict(
    head="3efec7673ddd1237363584f4b7b2a3d3f72d61bd",
    tree="d2b26e6b83a63fa65179042ff8e1c769a5d4472c",
    manifest_sha="c2bf7591c85f96f86845d16548589c77b4b43c59ee1b153b0563d568f7a233cc",
)
DATA_FILES, CAS_COUNT = 29460, 19089
INPUTS = {
    "C06_MIRROR_INTERRUPT156.json": "788a320e0e6cf3de5852612c3c2dcc1b3fe7b137fff272e66151c1797f52110e",
    "C06_POST_INTERRUPT_PARTIALS156.json": "5719d4f8e01865318139883d2d3800f677ccafd5aad4fcd66244d1651f735a74",
}
V1_SHA = "bde0a3da50b113796af37c9d99f69dd7b5b9f17e57930dd8440dc70ae4969b0a"
V1_STOP_SHA = "8819bdf256aecc4e5bdb0bd9f355732632b1862514e765960abfe641b5483824"
QUARANTINE = "bulk_preseed156_quarantine"
PROTECTED_HISTORY = {
    "hot_operations156",
    QUARANTINE,
    "supplemental_readiness_cleanup156",
}


def exists(path):
    return os.path.lexists(path)


def directory(path):
    H.need(
        path.is_dir() and not path.is_symlink() and path.resolve() == path,
        "requires exact real directory: " + str(path),
    )
    s = path.stat()
    return dict(path=str(path), device=s.st_dev, inode=s.st_ino)


def fsync_directory(path):
    directory(path)
    before = path.stat()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        now = os.fstat(fd)
        H.need(
            (now.st_dev, now.st_ino) == (before.st_dev, before.st_ino),
            "opened directory changed",
        )
        os.fsync(fd)
    finally:
        os.close(fd)


def ancestry(path, root):
    H.need(path.is_relative_to(root), "directory outside fixed root")
    while True:
        yield path
        if path == root:
            break
        path = path.parent


def rename_no_replace(source, destination):
    libc = ctypes.CDLL(None, use_errno=True)
    H.need(hasattr(libc, "renameat2"), "renameat2 required; no overwrite fallback")
    fn = libc.renameat2
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    fn.restype = ctypes.c_int
    ctypes.set_errno(0)
    if fn(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        raise OSError(
            ctypes.get_errno(), "renameat2 NOREPLACE failed", str(destination)
        )


def syncfs_barrier(root):
    libc = ctypes.CDLL(None, use_errno=True)
    H.need(hasattr(libc, "syncfs"), "syncfs required; no weaker barrier fallback")
    fn = libc.syncfs
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        ctypes.set_errno(0)
        if fn(fd) != 0:
            raise OSError(ctypes.get_errno(), "external syncfs failed")
    finally:
        os.close(fd)


def fixed_sources():
    H.need(
        H.ROOT == ROOT
        and H.EXTERNAL == EXTERNAL
        and H.LOGICAL == EXTERNAL
        and H.HOT == ROOT.parent / "quartz_origin156_backup_hot_20261205"
        and H.OPS == H.HOT.with_name(H.HOT.name + "_operations")
        and OPS != H.OPS
        and H.BRANCH == "research/quartz-origin156-amortized-memory-20261205",
        "fixed source paths/ref differ",
    )
    H.need(
        H.stable_sha(Path(H.__file__))[0] == ADAPTER_SHA
        and H.stable_sha(Path(C.__file__))[0] == CHECKER_SHA
        and H.stable_sha(H.D / "common156.py")[0] == H.COMMON_SHA,
        "immutable source pin differs",
    )


def owned_inputs():
    values = {
        name: H.read_json_verified(OPS / name, digest)
        for name, digest in INPUTS.items()
    }
    interrupt = values["C06_MIRROR_INTERRUPT156.json"]
    partial = values["C06_POST_INTERRUPT_PARTIALS156.json"]
    H.need(
        interrupt["schema"] == "origin156_owned_storage_interrupt/v1"
        and interrupt["head"] == C06["head"]
        and interrupt["external_published_stage"] == "C05"
        and interrupt["HOT_published_stage"] == "C06"
        and interrupt["data_or_partial_deleted"] is False
        and interrupt["STATE_or_ledger_or_adapter_changed"] is False
        and interrupt["interruption_is_not_success"] is True,
        "owned interrupt receipt differs",
    )
    H.need(
        partial["schema"] == "origin156_post_interrupt_partial_inventory/v1"
        and partial["owned_writers_exited"] is True
        and partial["interrupt_receipt"] == str(OPS / "C06_MIRROR_INTERRUPT156.json")
        and partial["files_mutated"] is False
        and partial["unix_ns"] >= interrupt["unix_ns"],
        "post-interrupt inventory differs",
    )
    owners = interrupt["controlled_processes"]
    H.need(
        len(owners) == 2 and {p["signal"] for p in owners} == {"SIGINT", "SIGTERM"},
        "owned process coverage differs",
    )
    for owner in owners:
        H.need(
            type(owner["pid"]) is int
            and owner["pid"] > 0
            and not Path("/proc", str(owner["pid"])).exists(),
            "recorded PID exists; startticks were not captured, so PID reuse also refuses",
        )
        script = Path(owner["owned_script"])
        H.need(
            script.is_relative_to(OPS)
            and H.stable_sha(script)[0] == owner["script_sha256"],
            "owned script changed",
        )
    writer = next(p for p in owners if p["signal"] == "SIGINT")
    return dict(
        receipts=values,
        partials=partial["partial_files"],
        writer=writer,
        identities={
            name: dict(path=str(OPS / name), sha256=digest)
            for name, digest in INPUTS.items()
        },
    )


def v1_stop_proof(initial, prewrite):
    path = OPS / "C06_BULK_V1_STOP156.json"
    value = H.read_json_verified(path, V1_STOP_SHA)
    H.need(
        value["schema"] == "origin156_bulk_v1_prewrite_stop/v1"
        and value["source_sha256"] == V1_SHA
        and value["head"] == C06["head"]
        and value["phase"] == "plan"
        and value["helper_write_bytes_before_signal"] == 0
        and all(
            value[k] is True
            for k in (
                "no_PLAN_or_audit",
                "no_quarantine",
                "original_partial_unchanged",
                "no_scientific_inputs_or_objects_deleted",
            )
        ),
        "V1 stop/no-write proof differs",
    )
    H.need(
        value["publication_and_STATE_unchanged"]
        == dict(
            PUBLICATION=initial["external_publication_sha256"],
            STATE=initial["state_sha256"],
        ),
        "V1 stopped boundary no longer matches STATE/publication",
    )
    H.need(
        {r["pid"] for r in value["controlled_processes"]} == {1704797, 1704805},
        "V1 owned PID coverage differs",
    )
    for row in value["controlled_processes"]:
        H.need(
            row["exited"] is True and not Path("/proc", str(row["pid"])).exists(),
            "recorded V1 PID still present",
        )
        H.need(
            H.stable_sha(Path(row["script"]))[0] == row["script_sha256"],
            "recorded V1 script changed",
        )
    dispatch = value["V1_dispatch"]
    H.need(
        dispatch["helper_sha256"] == V1_SHA
        and dispatch["exit_code"] == -2
        and dispatch["mirror_or_checkpoint_invoked"] is False
        and dispatch["candidate_admitted"] is False,
        "V1 stopped dispatch differs",
    )
    H.need(
        not exists(OPS / "bulk_preseed156"),
        "V1 audit appeared; fresh no-write boundary required",
    )
    if prewrite:
        H.need(
            not exists(H.EXTERNAL / QUARANTINE),
            "quarantine exists before V2; refuse new attempt",
        )
    return dict(path=str(path), sha256=V1_STOP_SHA)


def quiescence():
    result = C.process_references((H.RUN, H.HOT, H.OPS, H.EXTERNAL))
    H.need(
        not result["observed_users"],
        "controlled RUN/HOT/STATE/external users still active",
    )
    return result


def context():
    fixed_sources()
    dirs = {
        str(p): directory(p)
        for p in (
            H.ROOT,
            H.HOT,
            H.HOT / "objects",
            H.OPS,
            OPS,
            H.EXTERNAL,
            H.EXTERNAL / "objects",
        )
    }
    H.need(
        dirs[str(H.HOT)]["device"]
        == dirs[str(OPS)]["device"]
        != dirs[str(H.EXTERNAL)]["device"],
        "HOT/mainOPS must remain independent of external device",
    )
    state = H.load_state()
    state_sha = H.stable_sha(H.OPS / "STATE156.json")[0]
    hot, external = H.package(H.HOT), H.package(H.EXTERNAL)
    H.need(
        state["last_external_stage"] == external["latest"]["stage"] == "C05"
        and hot["latest"]["stage"] == "C06"
        and all(hot["latest"][key] == value for key, value in C06.items())
        and hot["latest"]["data_files"] == DATA_FILES
        and len(hot["sizes"]) == CAS_COUNT
        and state["external_publication_text"] == external["publication_text"]
        and state["external_publication_sha"] == external["publication_sha"],
        "requires exact interrupted C05/C06 boundary",
    )
    H.publication_extension(
        external["publication_text"], hot["publication_text"], "C06"
    )
    H.need(
        set(state["external_cas_stats"]) == set(external["sizes"]),
        "C05 STATE coverage differs",
    )
    for digest in external["sizes"]:
        H.need(
            H.stamp(H.EXTERNAL / "objects" / digest)
            == state["external_cas_stats"][digest],
            "published C05 CAS stat changed",
        )
    H.verify_remote(hot["latest"])
    return dict(
        directories=dirs,
        state_sha256=state_sha,
        external_publication_sha256=external["publication_sha"],
        hot_publication_sha256=hot["publication_sha"],
        latest=hot["latest"],
    ), hot


def active_partials():
    result = set()
    for base, dirs, files in os.walk(H.EXTERNAL, followlinks=False):
        if Path(base) == H.EXTERNAL:
            dirs[:] = [n for n in dirs if n not in PROTECTED_HISTORY]
        for name in dirs:
            H.need(not name.endswith(".partial"), "unknown partial directory")
            directory(Path(base) / name)
        for name in files:
            if name.endswith(".partial"):
                result.add(str((Path(base) / name).relative_to(H.EXTERNAL)))
    return result


def plan(hot, owned, initial):
    # CAS source bytes are intentionally deferred unless copied. The unchanged
    # original mirror still hashes every HOT CAS with full_cas=True before PUB.
    state = H.read_json_verified(H.OPS / "STATE156.json", initial["state_sha256"])
    rows = []
    sources = [
        ("objects/" + digest, digest, size, "CAS")
        for digest, size in sorted(hot["sizes"].items())
    ]
    sources += [
        (str(rel), None, None, "metadata")
        for rel in H.metadata_files(H.HOT)
        if str(rel) != "PUBLICATION156.jsonl"
    ]
    for rel, expected, size, kind in sources:
        H.safe(rel)
        source, target = H.HOT / rel, H.EXTERNAL / rel
        if kind == "CAS":
            before = H.stamp(source)
            digest = expected
        else:
            digest, before = H.stable_sha(source)
        H.need(
            (size is None or before["bytes"] == size)
            and before["nlink"] == 1
            and before["device"] == H.HOT.stat().st_dev,
            "HOT source size/stat/independence mismatch",
        )
        row = dict(
            relative=rel,
            kind=kind,
            sha256=digest,
            bytes=before["bytes"],
            source=str(source),
            destination=str(target),
            source_stat=before,
            action="copy_absent",
            source_full_hash_in_plan=(kind == "metadata"),
        )
        if exists(target):
            info = H.stamp(target)
            H.need(
                info["bytes"] == before["bytes"]
                and info["device"] == H.EXTERNAL.stat().st_dev,
                "existing destination size/device conflict",
            )
            published = (
                state["external_cas_stats"].get(digest) if kind == "CAS" else None
            )
            if published is not None and info == published:
                row.update(
                    action="reuse_published_C05",
                    destination_stat=info,
                    C05_state_stat=published,
                )
            else:
                actual, info = H.stable_sha(target)
                H.need(
                    actual == digest and info["bytes"] == before["bytes"],
                    "existing unindexed/metadata SHA conflict",
                )
                row.update(action="verified_existing_fresh", destination_stat=info)
        rows.append(row)
    by_path = {r["relative"] + ".partial": r for r in rows}
    listed = owned["partials"]
    H.need(
        len({p["relative"] for p in listed}) == len(listed), "duplicate owned partial"
    )
    H.need(
        active_partials() == {p["relative"] for p in listed},
        "unknown or missing active partial; no mutation permitted",
    )
    partials = []
    opened = {str(f["target"]) for f in owned["writer"]["open_files"]}
    for item in listed:
        rel = str(H.safe(item["relative"]))
        path = H.EXTERNAL / rel
        H.need(
            rel in by_path and item["path"] == str(path) and str(path) in opened,
            "partial not owned by interrupted writer",
        )
        row = by_path[rel]
        H.need(
            row["action"] == "copy_absent"
            and item["HOT_target"] == row["source"]
            and row["source"] in opened,
            "partial HOT/destination relationship differs",
        )
        digest, info = H.stable_sha(path)
        H.need(
            digest == item["sha256"]
            and all(
                info[key] == item[key]
                for key in ("bytes", "device", "inode", "mtime_ns", "ctime_ns")
            ),
            "owned partial bytes/stat changed after inventory",
        )
        H.need(
            item["matches_complete_HOT"] is True
            and item["matches_HOT_prefix"] is True
            and digest == row["sha256"]
            and info["bytes"] == row["bytes"],
            "fixed owned partial must match complete HOT bytes",
        )
        partials.append(
            dict(
                relative=rel,
                source=str(path),
                sha256=digest,
                bytes=info["bytes"],
                before=info,
            )
        )
    return rows, partials


def ensure_parent(path, touched):
    for part in reversed(list(ancestry(path.parent, H.EXTERNAL))):
        if not exists(part):
            part.mkdir()
        H.need(
            directory(part)["device"] == H.EXTERNAL.stat().st_dev,
            "destination parent moved to another device",
        )
        touched.add(part)


def copy_without_fsync(row, touched):
    source, target = Path(row["source"]), Path(row["destination"])
    temp = target.with_name(target.name + ".partial")
    H.need(
        not exists(target)
        and not exists(temp)
        and H.stamp(source) == row["source_stat"],
        "copy target/partial/source changed",
    )
    ensure_parent(target, touched)
    h = hashlib.sha256()
    with source.open("rb") as src, temp.open("xb") as dst:
        opened = os.fstat(src.fileno())
        H.need(
            (opened.st_dev, opened.st_ino)
            == (row["source_stat"]["device"], row["source_stat"]["inode"]),
            "opened HOT source changed",
        )
        for block in iter(lambda: src.read(H.CHUNK), b""):
            h.update(block)
            dst.write(block)
        dst.flush()  # deliberately no per-file external fsync; final barrier is mandatory
    H.need(
        h.hexdigest() == row["sha256"] and H.stamp(source) == row["source_stat"],
        "HOT source changed while staging",
    )
    info = H.stamp(temp)
    H.need(
        info["bytes"] == row["bytes"]
        and info["nlink"] == 1
        and info["device"] == H.EXTERNAL.stat().st_dev
        and (info["device"], info["inode"])
        != (row["source_stat"]["device"], row["source_stat"]["inode"]),
        "staged copy not independent",
    )
    rename_no_replace(temp, target)
    return H.stamp(target)


def create_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    fsync_directory(path.parent)


def run():
    started = time.time_ns()
    wall = time.perf_counter()
    cpu = time.process_time()
    initial, hot = context()
    owned = owned_inputs()
    users = quiescence()
    stop = v1_stop_proof(initial, prewrite=True)
    rows, partials = plan(hot, owned, initial)
    H.need(
        context()[0] == initial and owned_inputs() == owned,
        "authority changed during planning",
    )
    H.git("bundle", "verify", str(H.HOT / hot["latest"]["bundle"]))
    quiescence()
    H.need(
        v1_stop_proof(initial, prewrite=True) == stop,
        "V1 stop proof changed before V2 mutation",
    )
    audit_base = OPS / "bulk_preseed156_v2"
    audit_base.mkdir(exist_ok=True)
    directory(audit_base)
    tag = "C06-" + str(started)
    audit = audit_base / tag
    audit.mkdir()
    create_json(
        audit / "PLAN.json",
        dict(
            context=initial,
            owned_inputs=owned,
            v1_stop=stop,
            rows=rows,
            partials=partials,
            process_check=users,
        ),
    )
    for path in ancestry(audit, OPS):
        fsync_directory(path)
    result = dict(
        schema="origin156_C06_bulk_preseed/v2",
        status="started",
        source_sha256=H.stable_sha(Path(__file__))[0],
        started_unix_ns=started,
        plan_sha256=H.stable_sha(audit / "PLAN.json")[0],
        staged=[],
        quarantined=[],
        verified=[],
        per_file_external_fsync=False,
        syncfs_calls=0,
        v1_stop=stop,
        full_HOT_source_validation_deferred_to_original_H_mirror=True,
        publication_or_STATE_modified=False,
        mirror_invoked=False,
        deleted_files=[],
        final_authority="unchanged original H.mirror(C06), not this unpublished staging receipt",
    )
    touched = {H.EXTERNAL}
    with (audit / "JOURNAL.jsonl").open("x") as journal:
        fsync_directory(audit)

        def event(kind, value):
            journal.write(
                json.dumps(
                    dict(event=kind, value=value), sort_keys=True, allow_nan=False
                )
                + "\n"
            )
            journal.flush()
            os.fsync(journal.fileno())  # local independent device only

        try:
            for partial in partials:
                source = Path(partial["source"])
                target = H.EXTERNAL / QUARANTINE / tag / partial["relative"]
                ensure_parent(target, touched)
                touched.update(ancestry(source.parent, H.EXTERNAL))
                H.need(
                    H.stamp(source) == partial["before"] and not exists(target),
                    "owned partial changed/quarantine conflict",
                )
                event("quarantine_intent", dict(**partial, destination=str(target)))
                rename_no_replace(source, target)
                actual, after = H.stable_sha(target)
                H.need(
                    actual == partial["sha256"]
                    and all(
                        after[k] == partial["before"][k]
                        for k in (
                            "device",
                            "inode",
                            "bytes",
                            "mode",
                            "mtime_ns",
                            "nlink",
                        )
                    ),
                    "quarantine changed owned partial identity/bytes",
                )
                item = dict(**partial, destination=str(target), after=after)
                result["quarantined"].append(item)
                event("quarantine_verified", item)
            for index, row in enumerate(rows, 1):
                if row["action"] == "copy_absent":
                    event("copy_intent", row)
                    info = copy_without_fsync(row, touched)
                    item = dict(
                        relative=row["relative"],
                        destination=row["destination"],
                        sha256=row["sha256"],
                        bytes=row["bytes"],
                        stat=info,
                    )
                    result["staged"].append(item)
                    event("copy_closed_not_yet_barrier_verified", item)
                if index % 500 == 0:
                    print(
                        json.dumps(
                            dict(
                                phase="unpublished_staging",
                                files=index,
                                copied=len(result["staged"]),
                            )
                        ),
                        flush=True,
                    )
            H.need(not active_partials(), "active partial remains after copying")
            event(
                "barrier_intent",
                dict(
                    root=str(H.EXTERNAL), directories=[str(p) for p in sorted(touched)]
                ),
            )
            result["syncfs_calls"] += 1
            syncfs_barrier(H.EXTERNAL)
            for path in sorted(touched, key=lambda p: (-len(p.parts), str(p))):
                fsync_directory(path)
            event("barrier_complete", dict(syncfs_calls=1, directories=len(touched)))
            for row in rows:
                if row["action"] == "reuse_published_C05":
                    info = H.stamp(Path(row["destination"]))
                    H.need(
                        info == row["C05_state_stat"],
                        "published C05 CAS changed before reuse",
                    )
                    method = "unchanged_published_C05_STATE_stat"
                    actual = row["sha256"]
                else:
                    actual, info = H.stable_sha(Path(row["destination"]))
                    H.need(
                        actual == row["sha256"] and info["bytes"] == row["bytes"],
                        "post-barrier destination readback mismatch",
                    )
                    method = "full_post_barrier_readback"
                result["verified"].append(
                    dict(
                        relative=row["relative"],
                        sha256=actual,
                        stat=info,
                        method=method,
                    )
                )
            for item in result["quarantined"]:
                actual, info = H.stable_sha(Path(item["destination"]))
                H.need(
                    actual == item["sha256"] and info == item["after"],
                    "quarantined evidence changed after barrier",
                )
            H.need(
                context()[0] == initial
                and owned_inputs() == owned
                and v1_stop_proof(initial, prewrite=False) == stop,
                "authority changed while staging",
            )
            for row, checked in zip(rows, result["verified"]):
                H.need(
                    H.stamp(Path(row["source"])) == row["source_stat"]
                    and H.stamp(Path(row["destination"])) == checked["stat"],
                    "source/destination changed after verification",
                )
            for item in result["quarantined"]:
                H.need(
                    H.stamp(Path(item["destination"])) == item["after"],
                    "quarantined partial changed before success",
                )
            all_cas = set(hot["sizes"])
            copied_cas = {
                r["sha256"]
                for r in rows
                if r["kind"] == "CAS" and r["action"] == "copy_absent"
            }
            reused_cas = {
                r["sha256"] for r in rows if r["action"] == "reuse_published_C05"
            }
            fresh_existing_cas = {
                r["sha256"]
                for r in rows
                if r["kind"] == "CAS" and r["action"] == "verified_existing_fresh"
            }
            fresh_after_cas = copied_cas | fresh_existing_cas
            H.need(
                not (reused_cas & fresh_after_cas)
                and reused_cas | fresh_after_cas == all_cas,
                "destination CAS checked/reused partition incomplete",
            )
            result.update(
                status="unpublished_staging_barrier_and_incremental_readback_verified",
                bytes_copied=sum(r["bytes"] for r in result["staged"]),
                source_CAS_fully_hashed=len(copied_cas),
                source_CAS_covered_by_manifest=len(all_cas),
                source_CAS_stream_hashed=sorted(copied_cas),
                source_CAS_deferred_to_original_mirror=sorted(all_cas - copied_cas),
                destination_CAS_reused_published_C05=sorted(reused_cas),
                destination_CAS_fresh_existing_pre_barrier=sorted(fresh_existing_cas),
                destination_CAS_fully_hashed_after_barrier=sorted(fresh_after_cas),
                destinations_fully_hashed_after_barrier=sum(
                    v["method"] == "full_post_barrier_readback"
                    for v in result["verified"]
                ),
                final_directory_barrier_count=len(touched),
            )
        except BaseException as error:
            result.update(
                status="failed_all_staged_and_quarantined_evidence_retained",
                error=repr(error),
            )
            raise
        finally:
            result.update(
                completed_unix_ns=time.time_ns(),
                elapsed_wall_s=time.perf_counter() - wall,
                process_cpu_s=time.process_time() - cpu,
            )
            event("final", result)
            create_json(audit / "RESULT.json", result)
    print(
        json.dumps(
            dict(
                status=result["status"],
                receipt=str(audit / "RESULT.json"),
                copied=len(result["staged"]),
                bytes_copied=result["bytes_copied"],
            )
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--quiescent", action="store_true")
    args = parser.parse_args()
    if not args.execute or not args.quiescent:
        parser.error(
            "requires --execute --quiescent after exact owned C06 interruption; fixed inputs only"
        )
    run()
