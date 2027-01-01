#!/usr/bin/env python3
"""Preserve a quiescent readiness point while external publication is pending."""

from pathlib import Path
import hashlib
import json
import os
import stat
import tarfile
import time
from common156 import D, ROOT, RUN, read, write, sha, git


def main():
    import research156 as R

    R.guard()
    output = ROOT.parent / "quartz_origin156_operations_20261205/readiness_snapshot"
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "C06_READINESS156.tar.gz"
    receipt = output / "C06_READINESS156.json"
    assert not archive.exists() and not receipt.exists(), (
        "retain previous snapshot attempt"
    )
    paths = {}
    for prefix, base in [("run", RUN), ("sources", D)]:
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".partial":
                paths[prefix + "/" + str(p.relative_to(base))] = p
    for name in (
        "memory153.rs",
        "memory155.rs",
        "memory156.rs",
        "state152.rs",
        "mod.rs",
        "hetero139_nn.rs",
    ):
        paths["native/" + name] = ROOT / "src/mcts" / name
    metadata = {}
    start = time.perf_counter_ns()
    for key, p in paths.items():
        s = p.stat()
        metadata[key] = {
            "sha256": sha(p),
            "bytes": s.st_size,
            "mode": stat.S_IMODE(s.st_mode),
            "identity": [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns],
        }
    with tarfile.open(archive, "w:gz", compresslevel=1, dereference=True) as tar:
        for key, p in paths.items():
            tar.add(p, arcname=key, recursive=False)
    with archive.open("rb") as f:
        os.fsync(f.fileno())
    checked = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            assert member.isfile() and member.name not in checked
            expected = metadata[member.name]
            stream = tar.extractfile(member)
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1048576), b""):
                h.update(block)
            assert h.hexdigest() == expected["sha256"]
            assert member.size == expected["bytes"] and member.mode == expected["mode"]
            checked.add(member.name)
    assert checked == set(metadata)
    for key, p in paths.items():
        s = p.stat()
        assert [
            s.st_dev,
            s.st_ino,
            s.st_size,
            s.st_mtime_ns,
            s.st_ctime_ns,
        ] == metadata[key]["identity"]
        assert sha(p) == metadata[key]["sha256"]
    result = {
        "schema": "origin156_quiescent_readiness_snapshot/v1",
        "status": "local_full_byte_verified",
        "publication_status": "C06 publication pending serialized C05 external mirror",
        "external_backup_claim": False,
        "head_at_snapshot": git("rev-parse", "HEAD"),
        "tree_at_snapshot": git("rev-parse", "HEAD^{tree}"),
        "source_sha256": sha(__file__),
        "release_sha256": sha(D / "RELEASE156.json"),
        "archive": str(archive),
        "archive_sha256": sha(archive),
        "archive_bytes": archive.stat().st_size,
        "data": metadata,
        "files_verified": len(metadata),
        "wall_ns": time.perf_counter_ns() - start,
        "scope": "Complete RUN, current research directory and six scoped native files; fresh full archive-member hashes and unchanged source-byte hashes; immutable before C07 science",
    }
    write(receipt, result)
    write(D / "C06_READINESS_SNAPSHOT156.json", result)
    print(
        "READINESS_SNAPSHOT156",
        json.dumps({k: v for k, v in result.items() if k != "data"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
