#!/usr/bin/env python3
"""Remove only materialized staging duplicates after final backup and restore."""

from pathlib import Path
import ctypes, json, os, shutil
import common157 as c


def main():
    restored = c.read(c.RUN / "RESTORE_C10157.json")
    assert (
        restored["status"] == "completed"
        and restored["all_retained_manifest_objects_present"]
    )
    pubs = [
        json.loads(line)
        for line in (c.BACKUP / "PUBLICATION157.jsonl").read_text().splitlines()
    ]
    assert pubs[-1]["stage"] == "C10" and pubs[-1]["head"] == restored["head"]
    assert c.sha(c.BACKUP / pubs[-1]["manifest"]) == restored["manifest_sha256"]
    manifest = c.read(c.BACKUP / pubs[-1]["manifest"])
    copied = c.read(c.RUN / "MATERIALIZATION157.json")
    assert copied["status"] == "completed"
    receipt = c.BACKUP / "DUPLICATE_CLEANUP157.json"
    assert not receipt.exists(), "completed cleanup must not be silently repeated"
    coverage = []
    for key in ("go", "integration"):
        group = copied[key]
        source = Path(group["source"])
        target = Path(group["target"])
        assert source.parent == c.ROOT.parent and source.name in (
            "quartz157_pending_go_20261206",
            "quartz157_pending_integration_20261206",
        )
        assert (
            source.is_dir() and not source.is_symlink() and target.is_relative_to(c.RUN)
        )
        actual = {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()}
        assert actual == set(group["members"])
        for rel, item in group["members"].items():
            original = source / rel
            canonical = target / rel
            raw_rel = str(canonical.relative_to(c.RUN))
            assert not original.is_symlink() and not canonical.is_symlink()
            assert c.sha(original) == c.sha(canonical) == item["sha256"]
            assert original.stat().st_size == canonical.stat().st_size == item["bytes"]
            assert (
                original.stat().st_mode & 0o777
                == canonical.stat().st_mode & 0o777
                == item["mode"]
            )
            assert manifest["raw_files"][raw_rel] == item
            assert c.sha(c.BACKUP / "objects" / item["sha256"]) == item["sha256"]
        coverage.append(
            {
                "source": str(source),
                "retained_canonical": str(target),
                "files": len(actual),
                "bytes": sum(item["bytes"] for item in group["members"].values()),
            }
        )
    for group in coverage:
        shutil.rmtree(group["source"])
    result = {
        "schema": "origin157_verified_duplicate_cleanup/v1",
        "status": "completed",
        "published_head": restored["head"],
        "manifest_sha256": restored["manifest_sha256"],
        "removed_only_byte_and_mode_identical_staging_copies": coverage,
        "source_sha256": c.sha(__file__),
        "unique_raw_failures_and_corrected_binaries_retained": True,
    }
    c.write(receipt, result)
    with receipt.open("rb") as f:
        os.fsync(f.fileno())
    fd = os.open(c.BACKUP, os.O_RDONLY)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.syncfs(fd) != 0:
            raise OSError(ctypes.get_errno(), "cleanup receipt sync failed")
    finally:
        os.close(fd)
    assert c.read(receipt) == result
    c.write(c.RUN / "DUPLICATE_CLEANUP157.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
