#!/usr/bin/env python3
"""Retain every readiness member in final CAS without duplicating its big archive."""

import argparse
import hashlib
import os
from pathlib import Path
import tarfile
from common156 import D, ROOT, RUN, read, write, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiescent", action="store_true")
    args = parser.parse_args()
    assert args.quiescent, "controlled scientific writers must have completed"
    index_path = D / "C06_READINESS_SNAPSHOT156.json"
    snapshot = read(index_path)
    archive = Path(snapshot["archive"])
    expected_archive = (
        ROOT.parent
        / "quartz_origin156_operations_20261205/readiness_snapshot/C06_READINESS156.tar.gz"
    )
    assert archive == expected_archive and sha(archive) == snapshot["archive_sha256"]
    store = RUN / "verification156/readiness_snapshot/objects"
    store.mkdir(parents=True, exist_ok=True)
    assert store.resolve().is_relative_to(RUN.resolve()) and not store.is_symlink()
    projection = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            key = member.name
            path = Path(key)
            assert not path.is_absolute() and ".." not in path.parts and member.isfile()
            assert key in snapshot["data"] and key not in projection
            expected = snapshot["data"][key]
            assert member.size == expected["bytes"] and member.mode == expected["mode"]
            if path.parts[0] == "run":
                carrier = RUN.joinpath(*path.parts[1:])
                assert carrier.resolve().is_relative_to(RUN.resolve())
                assert (
                    carrier.stat().st_size == expected["bytes"]
                    and sha(carrier) == expected["sha256"]
                )
            else:
                assert path.parts[0] in ("sources", "native")
                carrier = store / expected["sha256"]
                assert not carrier.is_symlink()
            stream = tar.extractfile(member)
            h = hashlib.sha256()
            temporary = None
            output = None
            if path.parts[0] != "run" and not carrier.exists():
                temporary = carrier.with_name(carrier.name + ".partial")
                output = temporary.open("xb")
            try:
                for block in iter(lambda: stream.read(1048576), b""):
                    h.update(block)
                    if output is not None:
                        output.write(block)
                assert h.hexdigest() == expected["sha256"]
                if output is not None:
                    output.flush()
                    os.fsync(output.fileno())
            finally:
                if output is not None:
                    output.close()
            if temporary is not None:
                assert sha(temporary) == expected["sha256"] and not carrier.exists()
                os.replace(temporary, carrier)
                carrier.chmod(0o444)
            assert (
                carrier.stat().st_size == expected["bytes"]
                and sha(carrier) == expected["sha256"]
            )
            projection[key] = {
                "carrier": str(carrier.relative_to(RUN)),
                "sha256": expected["sha256"],
                "bytes": expected["bytes"],
                "original_mode": expected["mode"],
            }
    assert set(projection) == set(snapshot["data"])
    assert sha(archive) == snapshot["archive_sha256"]
    receipt = {
        "schema": "origin156_readiness_member_projection/v1",
        "status": "all_archive_members_byte_verified_in_run_carriers",
        "source_sha256": sha(__file__),
        "snapshot_index_sha256": sha(index_path),
        "archive_sha256": snapshot["archive_sha256"],
        "archive_path": str(archive),
        "archive_bytes": archive.stat().st_size,
        "members": projection,
        "archive_deleted": False,
        "deletion_gate": "Final external C10 full restore must verify every carrier digest and the projection, then exact local archive hash must match before deleting the superseded archive only.",
        "identity_scope": "Exact original member bytes and original modes preserved; compressed archive container bytes are a separate identity.",
    }
    write(D / "READINESS_PROJECTION156.json", receipt)
    print(
        "READINESS_PROJECTION156",
        len(projection),
        "members; archive retained",
        flush=True,
    )


if __name__ == "__main__":
    main()
