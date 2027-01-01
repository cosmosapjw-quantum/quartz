#!/usr/bin/env python3
"""Recover small unique legacy receipts; mark superseded C23/C24 raw as retired.

Read-only for all legacy inputs. Creates one new private output directory.
"""

from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import stat
import tarfile

ROOT = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_general_meta27_backups/retained_history"
)
ARCHIVE_SHA = "28c0795be2fbc6ce1900582cb481d7dfe9ae077550a705cc98a223acff563656"
MANIFEST_SHA = "3c8df9da6540e749af0c8d474269cba22b929d64196e8d3d30b35b236ce54ba5"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def identity(path):
    s = path.lstat()
    assert stat.S_ISREG(s.st_mode)
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = Path(args.output)
    assert output.is_absolute() and output.parent.resolve() == output.parent
    assert output.parent.is_dir() and not output.exists()
    output.mkdir(mode=0o700)
    archive, manifest = (
        ROOT / "UNIQUE_RESEARCH_AND_PROVENANCE.tar.gz",
        ROOT / "MEMBER_MANIFEST.jsonl.gz",
    )
    before = {str(f): identity(f) for f in (archive, manifest)}
    assert sha(manifest) == MANIFEST_SHA and sha(archive) == ARCHIVE_SHA
    unique = {}
    with gzip.open(manifest, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("disposition") == "retained_unique":
                assert row["cas_member"] not in unique
                unique[row["cas_member"]] = row
    assert len(unique) == 30
    extracted, retired, seen = [], [], set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.name not in unique:
                continue
            row = unique[member.name]
            assert member.isreg() and member.size == row["payload_bytes"]
            original = Path(row["source_path"])
            keep = original.suffix.lower() in {
                ".txt",
                ".json",
                ".jsonl",
                ".log",
                ".md",
                ".py",
                ".sh",
            }
            selected = output / (row["sha256"] + "__" + original.name) if keep else None
            h = hashlib.sha256()
            size = 0
            source = tar.extractfile(member)
            destination = selected.open("xb") if selected else None
            try:
                for b in iter(lambda: source.read(1024 * 1024), b""):
                    h.update(b)
                    size += len(b)
                    if destination:
                        destination.write(b)
                if destination:
                    destination.flush()
                    os.fsync(destination.fileno())
            finally:
                if destination:
                    destination.close()
            assert h.hexdigest() == row["sha256"] and size == row["payload_bytes"]
            seen.add(member.name)
            record = dict(
                original=row, payload_verified_sha256=h.hexdigest(), bytes=size
            )
            if keep:
                assert sha(selected) == row["sha256"]
                extracted.append(
                    dict(
                        record,
                        source=str(selected),
                        archive_path="legacy_unique/" + selected.name,
                        role="unique_legacy_receipt",
                        sha256=row["sha256"],
                    )
                )
            else:
                retired.append(
                    dict(
                        record,
                        reason="obsolete_C23_C24_trace_or_native_release; no current156_or_next157_consumer",
                    )
                )
    assert seen == set(unique)
    assert {str(f): identity(f) for f in (archive, manifest)} == before
    receipt = dict(
        schema="quartz_legacy_unique_compaction/v1",
        status="selected_legacy_receipts_recovered_no_input_deletion",
        original_archive_sha256=ARCHIVE_SHA,
        original_member_manifest_sha256=MANIFEST_SHA,
        original_unique_payloads=30,
        all30_payloads_verified=True,
        sources=extracted,
        retained_bytes=sum(r["bytes"] for r in extracted),
        retired=retired,
        retired_bytes=sum(r["bytes"] for r in retired),
        policy="Original historical source code is retained by the current all-refs Git bundle; old dense traces and compiled releases are intentionally retired, including unique bytes.",
    )
    raw = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    dst = output / "LEGACY_UNIQUE_COMPACTION156.json"
    with dst.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(
        json.dumps(
            dict(
                path=str(dst),
                sha256=hashlib.sha256(raw).hexdigest(),
                retained=len(extracted),
                retained_bytes=receipt["retained_bytes"],
                retired=len(retired),
                retired_bytes=receipt["retired_bytes"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
