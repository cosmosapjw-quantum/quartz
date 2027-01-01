#!/usr/bin/env python3
"""Optional CAS dedup, only after completed C05 and before C06.

Run with Python -B, logs outside RUN/HOT/OPS/external, and --execute --quiescent.
This adds hardlinks only. It neither publishes nor changes any ledger/STATE.
The two external names share bytes and are NOT independent backups. The pinned
adapter independently copies RUN into HOT and fully hashes unknown external CAS.
"""

import argparse
import json
import os
from pathlib import Path
import re
import time

import hot_backup156 as H
import cleanup_hot_backup156 as C

ADAPTER_SHA = "78dcc8343549b1df8247d4cc16787cfb9a2aae5d3b43d0df41530b984436ddac"
CLEANUP_SHA = "5c45d96bc731976878da80e1be86d07523be37e9f43e1f83e750dc2e063cfa26"
C05_HEAD = "d2cf35ba306237dbb37ad9b234882051c3071960"
FIXED_ROOT = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205"
)
FIXED_EXTERNAL = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"
)
PARENT = Path("/mnt/extdrive/QuartzResearch/quartz_origin155_causal_memory_backups")
PARENT_HOT = FIXED_ROOT.parent / "quartz_origin155_backup_hot_20261205"
PARENT_OPS = PARENT_HOT.with_name(PARENT_HOT.name + "_operations")
PARENT_MANIFEST_SHA = "46b1b7365b9b49444e185cc1ba64837483c88422c4908ff9389ec88b26fef043"
PARENT_READBACK_SHA = "aba15663b118bb00063d74d6b11da141e037c67154ef4d68bcab1a0e6d231538"
EXCLUDED = {"target", "__pycache__", ".git"}


def present(path):
    return os.path.lexists(path)


def directory(path):
    H.need(
        path.is_dir() and not path.is_symlink() and path.resolve() == path,
        "directory must be its exact real path: " + str(path),
    )
    s = path.stat()
    return dict(path=str(path), device=s.st_dev, inode=s.st_ino)


def fixed_sources():
    H.need(
        H.ROOT == FIXED_ROOT
        and H.EXTERNAL == FIXED_EXTERNAL
        and H.LOGICAL == H.EXTERNAL
        and H.RUN
        == FIXED_ROOT.parent / "quartz_origin156_amortized_memory_run_20261205"
        and H.HOT == FIXED_ROOT.parent / "quartz_origin156_backup_hot_20261205"
        and H.OPS == H.HOT.with_name(H.HOT.name + "_operations")
        and H.D
        == FIXED_ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
        and H.BRANCH == "research/quartz-origin156-amortized-memory-20261205",
        "fixed156 paths/ref changed",
    )
    H.need(
        H.stable_sha(Path(H.__file__))[0] == ADAPTER_SHA
        and H.stable_sha(Path(C.__file__))[0] == CLEANUP_SHA
        and H.stable_sha(H.D / "common156.py")[0] == H.COMMON_SHA,
        "reviewed source pin changed",
    )


def quiescence():
    result = C.process_references((H.RUN, H.HOT, H.OPS, H.EXTERNAL, PARENT))
    H.need(
        not result["observed_users"],
        "active RUN/storage users; stop controlled writers and log outside their roots",
    )
    return result  # Same-UID observations supplement, never replace, explicit acknowledgement.


def parent_final():
    """Validate pinned final155 authority and completed cleanup, not all parent CAS."""
    H.need(
        not present(PARENT_HOT) and not present(PARENT_OPS),
        "parent155 HOT/OPS cleanup must already be complete before inode metadata changes",
    )
    directory(PARENT)
    directory(PARENT / "objects")
    pub = PARENT / "PUBLICATION155.jsonl"
    pub_sha, before = H.stable_sha(pub)
    text = pub.read_text()
    H.need(
        text.endswith("\n") and H.stamp(pub) == before,
        "parent publication changed/incomplete",
    )
    rows = [json.loads(line) for line in text.splitlines() if line]
    H.need(
        [r["stage"] for r in rows] == list(H.ORDER),
        "parent requires completed20-stage ledger",
    )
    latest = rows[-1]
    H.need(
        latest["head"] == latest["remote"] == H.BASE
        and latest["manifest"] == "MANIFEST-C10.json"
        and latest["manifest_sha"] == PARENT_MANIFEST_SHA,
        "parent final publication identity differs",
    )
    manifest_path = PARENT / latest["manifest"]
    m = H.read_json_verified(manifest_path, PARENT_MANIFEST_SHA)
    H.need(
        all(
            m[k] == latest[k]
            for k in (
                "stage",
                "head",
                "tree",
                "bundle",
                "bundle_sha",
                "mathharness_sha",
            )
        )
        and m["base"] == "25db97642444e38c74facf7eca6fa0ad120a681f"
        and m["data_meta_schema"] == "origin155_run_file_metadata/v1"
        and set(m["data"]) == set(m["data_meta"])
        and len(m["data"]) == latest["data_files"],
        "parent final manifest fields differ",
    )
    sizes, refs = {}, {}
    for rel, digest in m["data"].items():
        H.safe(rel)
        H.need(
            isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
            "invalid parent digest",
        )
        meta = m["data_meta"][rel]
        size = meta["bytes"]
        H.need(
            type(size) is int
            and size >= 0
            and sizes.get(digest, size) == size
            and type(meta["mode"]) is int
            and 0 <= meta["mode"] <= 0o7777
            and meta["restore_type"] == "regular_file_from_verified_bytes",
            "parent size/mode/type conflict",
        )
        sizes[digest] = size
        refs.setdefault(digest, []).append(rel)
    readback_path = PARENT / "READBACK-C10.json"
    rb = H.read_json_verified(readback_path, PARENT_READBACK_SHA)
    H.need(
        rb["status"] == "implementation_verified"
        and rb["stage"] == "C10"
        and rb["head"] == H.BASE
        and rb["tree"] == m["tree"]
        and rb["manifest_sha256"] == PARENT_MANIFEST_SHA
        and rb["publication"] == latest
        and Path(rb["backup_directory_used"]).resolve() == PARENT,
        "parent final external restore identity differs",
    )
    matches = []
    for path in sorted(
        (PARENT / "hot_operations155").glob("CLEANUP-C10-*/RESULT.json")
    ):
        digest, _ = H.stable_sha(path)
        value = H.read_json_verified(path, digest)
        if value.get("status") != "verified_duplicates_removed":
            continue
        H.need(
            value["schema"] == "origin155_verified_HOT_duplicate_cleanup/v1"
            and value["head"] == H.BASE
            and value["tree"] == m["tree"]
            and value["manifest_sha256"] == PARENT_MANIFEST_SHA
            and value["readback_sha256"] == PARENT_READBACK_SHA
            and value["publication_sha256"] == pub_sha
            and value["publication_stages"] == 20
            and set(value["removed_paths"]) == {str(PARENT_HOT), str(PARENT_OPS)},
            "parent cleanup identity differs",
        )
        matches.append(dict(path=str(path), sha256=digest))
    H.need(
        len(matches) == 1, "requires exactly one completed parent155 cleanup receipt"
    )
    return dict(
        sizes=sizes,
        refs=refs,
        publication_sha256=pub_sha,
        latest=latest,
        manifest=dict(path=str(manifest_path), sha256=PARENT_MANIFEST_SHA),
        readback=dict(path=str(readback_path), sha256=PARENT_READBACK_SHA),
        cleanup=matches[0],
        validation_scope="Pinned final manifest, completed ledger, pinned restore and cleanup; only selected CAS bytes freshly hashed",
    )


def completed_c05():
    fixed_sources()
    directories = {
        str(p): directory(p)
        for p in (
            H.ROOT,
            H.RUN,
            H.HOT,
            H.OPS,
            H.EXTERNAL,
            H.EXTERNAL / "objects",
            PARENT,
            PARENT / "objects",
        )
    }
    H.need(
        directories[str(H.EXTERNAL)]["device"]
        == directories[str(PARENT)]["device"]
        == directories[str(H.EXTERNAL / "objects")]["device"]
        == directories[str(PARENT / "objects")]["device"],
        "external156 and parent155 CAS must share the same device",
    )
    H.need(
        directories[str(H.HOT)]["device"]
        == directories[str(H.RUN)]["device"]
        != directories[str(H.EXTERNAL)]["device"],
        "RUN/HOT must remain on the independent device",
    )
    state_path = H.OPS / "STATE156.json"
    state_sha, _ = H.stable_sha(state_path)
    state = H.load_state()
    hot, external = H.package(H.HOT), H.package(H.EXTERNAL)
    latest = external["latest"]
    H.need(
        state["last_external_stage"]
        == latest["stage"]
        == hot["latest"]["stage"]
        == "C05"
        and latest["head"] == C05_HEAD
        and hot["latest"] == latest
        and state["external_publication_text"]
        == hot["publication_text"]
        == external["publication_text"]
        and state["external_publication_sha"] == external["publication_sha"]
        and set(state["external_cas_stats"]) == set(external["sizes"]),
        "C05 mirror/STATE/ledger incomplete or diverged",
    )
    for digest, size in external["sizes"].items():
        info = H.stamp(H.EXTERNAL / "objects" / digest)
        H.need(
            info == state["external_cas_stats"][digest] and info["bytes"] == size,
            "C05 indexed CAS stat changed",
        )
    receipts = []
    for path in sorted(H.OPS.glob("MIRROR-C05-*.json")):
        digest, _ = H.stable_sha(path)
        value = H.read_json_verified(path, digest)
        if (
            value.get("schema"),
            value.get("phase"),
            value.get("status"),
            value.get("head"),
            value.get("publication_sha256"),
            value.get("source_sha256"),
        ) != (
            "origin156_hot_storage_phase/v1",
            "MIRROR-C05",
            "external_stage_published",
            C05_HEAD,
            external["publication_sha"],
            ADAPTER_SHA,
        ):
            continue
        copy = H.EXTERNAL / "hot_operations156" / path.name
        H.need(
            H.stable_sha(copy)[0] == digest
            and value["publication_committed_after_material_verification"],
            "C05 mirror completion receipt not externally byte matched",
        )
        receipts.append(dict(path=str(path), external_path=str(copy), sha256=digest))
    H.need(receipts, "completed external C05 mirror receipt missing")
    H.verify_remote(latest)
    return dict(
        directories=directories,
        latest=latest,
        publication_sha256=external["publication_sha"],
        state=dict(path=str(state_path), sha256=state_sha),
        mirror_receipts=receipts,
    )


def run_snapshot(hash_bytes=True):
    """Frozen regular RUN inventory. Exclusions match checkpoint directories.

    A .partial anywhere in eligible RUN is a refusal, not silently omitted work.
    A symlink is refused here even though the main checkpoint supports it.
    """
    directory(H.RUN)
    result = {}
    for base, dirs, files in os.walk(H.RUN, followlinks=False):
        dirs[:] = sorted(n for n in dirs if n not in EXCLUDED)
        for name in dirs:
            directory(Path(base) / name)
        for name in sorted(files):
            path = Path(base) / name
            H.need(path.suffix != ".partial", "unfinished RUN .partial: " + str(path))
            rel = str(path.relative_to(H.RUN))
            H.safe(rel)
            if hash_bytes:
                digest, info = H.stable_sha(path)
                result[rel] = dict(sha256=digest, stat=info)
            else:
                result[rel] = H.stamp(path)
    return result


def plan_links(parent, snapshot):
    """Preflight the whole intersection before the first link. No mutations."""
    refs = {}
    for rel, item in snapshot.items():
        digest = item["sha256"]
        if digest in parent["sizes"]:
            H.need(
                item["stat"]["bytes"] == parent["sizes"][digest],
                "RUN/parent digest size conflict",
            )
            refs.setdefault(digest, []).append(rel)
    plans = []
    for digest in sorted(refs):
        source, target = PARENT / "objects" / digest, H.EXTERNAL / "objects" / digest
        for path in (
            source.with_name(digest + ".partial"),
            target.with_name(digest + ".partial"),
        ):
            H.need(
                not present(path),
                "existing .partial must be preserved and reviewed: " + str(path),
            )
        actual, source_stat = H.stable_sha(source)
        H.need(
            actual == digest and source_stat["bytes"] == parent["sizes"][digest],
            "parent CAS full SHA/size mismatch",
        )
        H.need(
            source_stat["device"] == target.parent.stat().st_dev,
            "hardlink source and destination device differ",
        )
        row = dict(
            sha256=digest,
            bytes=source_stat["bytes"],
            source=str(source),
            destination=str(target),
            source_before=source_stat,
            parent_manifest_refs=parent["refs"][digest],
            current_RUN_refs=refs[digest],
        )
        if present(target):
            actual, destination_stat = H.stable_sha(target)
            H.need(
                actual == digest and destination_stat["bytes"] == source_stat["bytes"],
                "existing destination conflict",
            )
            row.update(
                action="verified_existing_no_change",
                destination_before=destination_stat,
            )
        else:
            row["action"] = "hardlink_absent"
        plans.append(row)
    return plans


def link_one(row):
    """No overwrite or rollback deletion. Source history keeps its original name."""
    source, target = Path(row["source"]), Path(row["destination"])
    H.need(
        row["action"] == "hardlink_absent"
        and not present(target)
        and not present(target.with_name(target.name + ".partial"))
        and not present(source.with_name(source.name + ".partial")),
        "target/.partial appeared after preflight",
    )
    H.need(H.stamp(source) == row["source_before"], "source changed after preflight")
    os.link(
        source, target, follow_symlinks=False
    )  # EEXIST/EXDEV are refusals, no fallback copy.
    actual, after = H.stable_sha(target)
    source_after = H.stamp(source)
    before = row["source_before"]
    H.need(
        actual == row["sha256"]
        and after["bytes"] == row["bytes"]
        and source_after == after,
        "new hardlink full readback/identity mismatch",
    )
    H.need(
        all(
            after[k] == before[k]
            for k in ("device", "inode", "bytes", "mode", "mtime_ns")
        )
        and after["nlink"] == before["nlink"] + 1,
        "unexpected source inode/content metadata transition",
    )
    return dict(
        **row,
        source_after=source_after,
        destination_after=after,
        shared_inode=True,
        independent_backup=False,
        full_destination_readback_sha256=actual,
    )


def create_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def preseed():
    started = time.time_ns()
    wall = time.perf_counter()
    cpu = time.process_time()
    context = completed_c05()
    before_users = quiescence()
    parent = parent_final()
    snapshot = run_snapshot()
    plans = plan_links(parent, snapshot)
    H.need(
        run_snapshot(False) == {k: v["stat"] for k, v in snapshot.items()},
        "RUN changed during preflight",
    )
    H.need(completed_c05() == context, "C05 context changed during preflight")
    quiescence()
    path = H.OPS / ("EXTERNAL-DEDUP-PRESEED-C05-" + str(started) + ".json")
    journal_path = path.with_suffix(".jsonl")
    H.need(
        not present(path) and not present(journal_path),
        "dedup receipt path already exists",
    )
    receipt = dict(
        schema="origin156_optional_external_CAS_dedup/v1",
        status="started",
        source_sha256=H.stable_sha(Path(__file__))[0],
        adapter_sha256=ADAPTER_SHA,
        cleanup_probe_sha256=CLEANUP_SHA,
        started_unix_ns=started,
        context=context,
        parent=parent,
        RUN_path=str(H.RUN),
        RUN_snapshot=snapshot,
        planned=plans,
        completed=[],
        process_check_before=before_users,
        shared_inode_not_independent_backup=True,
        HOT_remains_independent=True,
        modified_ledgers_or_STATE=False,
        deleted_or_overwritten_paths=[],
        journal=str(journal_path),
        directory_fsync_performed=False,
        durability_scope="Verified namespace and full file readback; not a crash-durable independent backup or publication",
    )
    # Append-only local journal preserves each intent/result even on abrupt exit.
    with journal_path.open("x") as journal:

        def event(kind, value):
            journal.write(
                json.dumps(
                    dict(event=kind, value=value), sort_keys=True, allow_nan=False
                )
                + "\n"
            )
            journal.flush()
            os.fsync(journal.fileno())

        event("preflight", receipt)
        try:
            for row in plans:
                if row["action"] == "hardlink_absent":
                    event("link_intent", row)
                    result = link_one(row)
                else:
                    H.need(
                        H.stamp(Path(row["source"])) == row["source_before"]
                        and H.stamp(Path(row["destination"]))
                        == row["destination_before"],
                        "existing CAS changed after preflight",
                    )
                    result = dict(
                        **row,
                        independent_backup_created=False,
                        shared_inode=all(
                            row["source_before"][k] == row["destination_before"][k]
                            for k in ("device", "inode")
                        ),
                    )
                receipt["completed"].append(result)
                event("verified_result", result)
            H.need(
                run_snapshot(False) == {k: v["stat"] for k, v in snapshot.items()},
                "frozen RUN changed during linking",
            )
            H.need(completed_c05() == context, "C05 context changed during linking")
            H.need(
                parent_final() == parent,
                "parent final authority changed during linking",
            )
            # New digests are not in C05 STATE, and parent authority files do not
            # certify current CAS bytes. Recheck every observed inode immediately
            # before success, accepting only our recorded link's nlink/ctime change.
            for row in receipt["completed"]:
                source, destination = Path(row["source"]), Path(row["destination"])
                linked = row["action"] == "hardlink_absent"
                source_expected = (
                    row["source_after"] if linked else row["source_before"]
                )
                destination_expected = (
                    row["destination_after"] if linked else row["destination_before"]
                )
                H.need(
                    present(source) and present(destination),
                    "completed CAS disappeared after verification",
                )
                H.need(
                    H.stamp(source) == source_expected
                    and H.stamp(destination) == destination_expected,
                    "completed CAS changed after verified readback",
                )
            receipt.update(
                status="verified_external_dedup_only",
                linked_objects=sum(r["action"] == "hardlink_absent" for r in plans),
                linked_logical_bytes=sum(
                    r["bytes"] for r in plans if r["action"] == "hardlink_absent"
                ),
                no_scientific_or_speedup_claim=True,
            )
        except BaseException as error:
            receipt.update(
                status="failed_existing_history_and_created_links_preserved",
                error=repr(error),
            )
            raise
        finally:
            receipt.update(
                completed_unix_ns=time.time_ns(),
                elapsed_wall_s=time.perf_counter() - wall,
                process_cpu_s=time.process_time() - cpu,
            )
            event("final", receipt)
            create_json(path, receipt)
    print(
        json.dumps(
            dict(
                status=receipt["status"],
                receipt=str(path),
                linked_objects=receipt["linked_objects"],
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
        help="Controlled scientific/checkpoint/mirror writers have fully exited",
    )
    args = ap.parse_args()
    if not args.execute or not args.quiescent:
        ap.error(
            "requires --execute --quiescent after completed C05 mirror/STATE and before C06; logs outside protected roots"
        )
    preseed()


if __name__ == "__main__":
    main()
