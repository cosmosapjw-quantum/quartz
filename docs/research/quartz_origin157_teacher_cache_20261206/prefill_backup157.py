#!/usr/bin/env python3
"""Batch-sync immutable CAS payloads before the ordinary published checkpoint.

Does not alter the frozen scientific producer. Must run only when raw writers
are stopped. Existing checkpoint still creates and verifies its own manifest.
"""

import ctypes, json, os, shutil, time
from pathlib import Path
from common157 import RUN, BACKUP, sha, write


def main():
    objects = BACKUP / "objects"
    objects.mkdir(exist_ok=True)
    new = []
    existing = 0
    w0 = time.perf_counter_ns()
    c0 = time.process_time_ns()
    for path in sorted(RUN.rglob("*")):
        if (
            not path.is_file()
            or path.is_symlink()
            or path.suffix == ".partial"
            or "__pycache__" in path.parts
        ):
            continue
        before = path.stat()
        digest = sha(path)
        dest = objects / digest
        if dest.exists():
            existing += 1
            continue
        temp = objects / (digest + ".prefill.partial")
        with temp.open("xb") as dst, path.open("rb") as src:
            shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (
            after.st_size,
            after.st_mtime_ns,
        )
        assert temp.stat().st_size == before.st_size and sha(temp) == digest
        os.rename(temp, dest)
        new.append(
            {
                "sha256": digest,
                "bytes": before.st_size,
                "path": str(path.relative_to(RUN)),
            }
        )
    fd = os.open(objects, os.O_RDONLY)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.syncfs(fd)
        if result != 0:
            raise OSError(ctypes.get_errno(), "syncfs failed")
    finally:
        os.close(fd)
    for item in new:
        assert sha(objects / item["sha256"]) == item["sha256"]
    result = {
        "schema": "origin157_batch_synced_prefill/v1",
        "created": new,
        "previously_present_files": existing,
        "independent_post_sync_readback": True,
        "cpu_ns": time.process_time_ns() - c0,
        "wall_ns": time.perf_counter_ns() - w0,
        "source_sha256": sha(__file__),
        "scope": "raw CAS preparation only; publication requires common157 checkpoint manifest+bundle+remote verification",
    }
    write(BACKUP / ("PREFILL-" + str(time.time_ns()) + ".json"), result)
    print(
        json.dumps({k: v for k, v in result.items() if k != "created"}, sort_keys=True),
        len(new),
        flush=True,
    )


if __name__ == "__main__":
    main()
