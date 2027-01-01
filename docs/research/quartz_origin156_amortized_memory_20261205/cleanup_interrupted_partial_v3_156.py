#!/usr/bin/env python3
"""Remove the sole owned interrupted duplicate after full external C10 restore."""

import json
import os
from pathlib import Path
import sys
import time

D = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205/docs/research/quartz_origin156_amortized_memory_20261205"
)
sys.path.insert(0, str(D))
sys.path.insert(0, str(D / "archive_cleanup"))
import hot_backup156 as H
import cleanup_hot_backup156 as C
import cleanup_readiness_archive156 as A


def main():
    assert __debug__ and sys.argv[1:] == ["--execute", "--quiescent"]
    assert (
        H.stable_sha(Path(A.__file__))[0]
        == "6ec341bca1817deb65cfc06254c872f1428a65020e35b8f7d25654e74d13bdc1"
    )
    A.fixed_sources()
    dispatch = H.read_json_verified(A.OPS / "BULK_C06_PRESEED_V3_DISPATCH156.json")
    assert dispatch["exit_code"] == 0
    receipt = Path(dispatch["result"]["receipt"])
    assert (
        receipt.is_relative_to(A.OPS / "bulk_preseed156_v3")
        and receipt.name == "RESULT.json"
    )
    bulk = H.read_json_verified(receipt, dispatch["receipt_sha256"])
    assert (
        bulk["status"]
        == "unpublished_portable_staging_barrier_and_incremental_readback_verified"
    )
    assert (
        bulk["source_sha256"]
        == "909b056e585d9c525a72df34a9799f1bef773093247a513dfaf74fc111adab0a"
    )
    assert len(bulk["quarantined"]) == 1
    item = bulk["quarantined"][0]
    digest = "dbcdf32735aa9979beeee5a881dbcda8ca7c74635ea2ee2b01e69518df196811"
    relative = "objects/" + digest + ".partial"
    assert (
        item["relative"] == relative
        and item["sha256"] == digest
        and item["bytes"] == 3242596
    )
    target = Path(item["destination"])
    assert (
        target
        == H.EXTERNAL / "bulk_preseed156_quarantine" / receipt.parent.name / relative
    )
    parent_identity = A.directory(target.parent)
    package = H.package(H.EXTERNAL)
    readback_path = H.EXTERNAL / "READBACK-C10.json"
    readback_sha = H.stable_sha(readback_path)[0]
    readback = H.read_json_verified(readback_path, readback_sha)
    C.check_readback(package, readback, H.EXTERNAL)
    assert (
        readback["post_probe_all_restored_files_verified"]
        == package["latest"]["data_files"]
    )
    H.verify_remote(package["latest"])
    assert package["sizes"][digest] == item["bytes"]
    canonical = H.EXTERNAL / "objects" / digest
    target_sha, target_stat = H.stable_sha(target)
    canonical_sha, canonical_stat = H.stable_sha(canonical)
    assert target_sha == canonical_sha == digest and target_stat == item["after"]
    assert canonical_stat["bytes"] == target_stat["bytes"] == item["bytes"]
    census = C.process_references((target, H.EXTERNAL))
    assert not census["observed_users"]
    tag = "C10-" + str(time.time_ns())
    local = A.OPS / "interrupted_partial_cleanup156" / tag
    external = H.EXTERNAL / "supplemental_partial_cleanup156" / tag
    for path in (local, external):
        path.mkdir(parents=True)
        A.directory(path)
    evidence = dict(
        schema="origin156_interrupted_partial_cleanup/v1",
        status="verified_before_delete",
        head=package["latest"]["head"],
        publication_sha256=package["publication_sha"],
        readback_sha256=readback_sha,
        bulk_receipt=str(receipt),
        bulk_receipt_sha256=dispatch["receipt_sha256"],
        target=str(target),
        target_sha256=target_sha,
        target_stat=target_stat,
        canonical_CAS=str(canonical),
        canonical_stat=canonical_stat,
        removed_paths=[],
        process_check=census,
        source_sha256=H.stable_sha(Path(__file__))[0],
    )
    before = None
    try:
        before = A.receipt_pair(
            local / "BEFORE_DELETE.json", external / "BEFORE_DELETE.json", evidence
        )
        assert not C.process_references((target, H.EXTERNAL))["observed_users"]
        assert H.stable_sha(readback_path)[0] == readback_sha
        assert (
            H.stable_sha(H.EXTERNAL / "PUBLICATION156.jsonl")[0]
            == package["publication_sha"]
        )
        assert H.stamp(target) == target_stat and H.stamp(canonical) == canonical_stat
        fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            opened = os.fstat(fd)
            assert (opened.st_dev, opened.st_ino) == (
                parent_identity["device"],
                parent_identity["inode"],
            )
            assert A.directory(target.parent) == parent_identity
            assert H.stamp(target) == target_stat
            os.unlink(target.name, dir_fd=fd)
            evidence["removed_paths"].append(str(target))
            os.fsync(fd)
        finally:
            os.close(fd)
        assert not os.path.lexists(target) and H.stamp(canonical) == canonical_stat
        evidence.update(
            status="verified_interrupted_duplicate_removed",
            before=before,
            completed_unix_ns=time.time_ns(),
        )
        after = A.receipt_pair(
            local / "AFTER_DELETE.json", external / "AFTER_DELETE.json", evidence
        )
        final = dict(evidence, after=after)
        A.create_json(A.OPS / "INTERRUPTED_PARTIAL_CLEANUP156.json", final)
    except BaseException as error:
        failure = dict(
            schema=evidence["schema"],
            status="failed_after_delete"
            if evidence["removed_paths"]
            else "failed_duplicate_retained",
            error=repr(error),
            removed_paths=evidence["removed_paths"],
            before=before,
            target_path=str(target),
            target_path_exists=os.path.lexists(target),
            failed_unix_ns=time.time_ns(),
            no_rollback_or_other_deletion=True,
        )
        A.create_json(local / "FAILURE.json", failure)
        A.fsync_ancestry(local, A.OPS)
        raise
    print(
        json.dumps(
            dict(
                status=final["status"],
                removed_paths=final["removed_paths"],
                after=after,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
