#!/usr/bin/env python3
"""Verified second-device backup placement without changing frozen science code."""

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

import common155 as C

DESTINATION = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin155_causal_memory_backups"
)
OLD = C.BACKUP.with_name(C.BACKUP.name + ".local_C06_verified")


def migrate():
    assert not C.BACKUP.is_symlink() and C.BACKUP.is_dir()
    assert not DESTINATION.exists() and not OLD.exists()
    publication = [
        json.loads(row)
        for row in (C.BACKUP / "PUBLICATION155.jsonl").read_text().splitlines()
    ]
    assert publication[-1]["stage"] == "C06"
    assert C.git("rev-parse", "HEAD") == publication[-1]["head"]
    assert shutil.disk_usage(DESTINATION.parent.parent).free > 50_000_000_000
    DESTINATION.mkdir(parents=True)
    inventory = {}
    for path in sorted(C.BACKUP.rglob("*")):
        if path.is_dir():
            continue
        assert path.is_file() and not path.is_symlink(), str(path)
        before = path.stat()
        relative = str(path.relative_to(C.BACKUP))
        digest = C.sha(path)
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        assert C.sha(target) == digest and target.stat().st_size == before.st_size
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        inventory[relative] = {
            "sha256": digest,
            "bytes": before.st_size,
            "original_mode": stat.S_IMODE(before.st_mode),
            "backup_mode": stat.S_IMODE(target.stat().st_mode),
        }
        if len(inventory) % 200 == 0:
            print("MIGRATION155_VERIFIED", len(inventory), flush=True)
    assert {
        str(path.relative_to(DESTINATION))
        for path in DESTINATION.rglob("*")
        if path.is_file()
    } == set(inventory)
    C.BACKUP.rename(OLD)
    try:
        C.BACKUP.symlink_to(DESTINATION, target_is_directory=True)
    except BaseException:
        OLD.rename(C.BACKUP)
        raise
    assert C.BACKUP.resolve() == DESTINATION.resolve()
    C.write(
        C.D / "STORAGE_MIGRATION155.json",
        {
            "schema": "origin155_verified_backup_relocation/v1",
            "status": "copy_verified_alias_installed_old_duplicate_retained_until_C07",
            "logical_backup_path": str(C.BACKUP),
            "physical_backup_path": str(DESTINATION),
            "old_duplicate_path": str(OLD),
            "files": inventory,
            "files_verified": len(inventory),
            "bytes_verified": sum(row["bytes"] for row in inventory.values()),
            "mode_scope": "Backup storage filesystem exposes0777; RUN modes remain unchanged and manifests preserve exact restore modes. Full restore executes on ext4.",
            "cloud_sync_claim": False,
            "source_sha256": C.sha(__file__),
            "reason": "11GiB live dataset plus new CAS and independent regular-file restore exceed free space on the live root device",
        },
    )
    print("MIGRATION155_COMPLETE", len(inventory), flush=True)


def preseed_parent_objects():
    """Avoid cross-device os.link for any byte-identical inherited CAS input.

    The frozen common checkpoint still hashes every source and every current/
    historical object. This preparatory copy only changes storage placement.
    """
    objects = C.BACKUP / "objects"
    parent = Path(
        "/home/cosmosapjw/Dropbox/personal_projects/quartz_origin154_cpu_memory_backups/objects"
    )
    copied = []
    seen = set()
    # Directory membership avoids one FUSE metadata round-trip per raw file.
    # The authoritative checkpoint still fully hashes the referenced objects.
    present = {path.name for path in objects.iterdir()}
    files_seen = 0
    for path in C.RUN.rglob("*"):
        if (
            not path.is_file()
            or any(part in path.parts for part in ("target", "__pycache__", ".git"))
            or path.suffix == ".partial"
        ):
            continue
        digest = C.sha(path)
        files_seen += 1
        if files_seen % 5000 == 0:
            print("PRESEED155_PROGRESS", files_seen, len(seen), flush=True)
        if digest in seen:
            continue
        seen.add(digest)
        target = objects / digest
        inherited = parent / digest
        if digest not in present and inherited.is_file():
            assert C.sha(inherited) == digest
            temporary = objects / (digest + ".preseed.partial")
            assert not temporary.exists()
            shutil.copyfile(inherited, temporary)
            assert C.sha(temporary) == digest
            os.replace(temporary, target)
            present.add(digest)
            copied.append(digest)
    print(
        "PRESEED155",
        json.dumps(
            {"unique_run_objects_seen": len(seen), "inherited_objects_copied": copied}
        ),
        flush=True,
    )


def cleanup_old():
    migration = C.read(C.D / "STORAGE_MIGRATION155.json")
    assert C.BACKUP.is_symlink() and C.BACKUP.resolve() == DESTINATION.resolve()
    assert OLD.is_dir() and not OLD.is_symlink()
    rows = [
        json.loads(row)
        for row in (C.BACKUP / "PUBLICATION155.jsonl").read_text().splitlines()
    ]
    latest = rows[-1]
    assert latest["stage"] == "C07"
    assert (
        C.git("ls-remote", "origin", "refs/heads/" + C.BR).split()[0] == latest["head"]
    )
    assert C.sha(C.BACKUP / latest["manifest"]) == latest["manifest_sha"]
    assert C.sha(C.BACKUP / latest["bundle"]) == latest["bundle_sha"]
    subprocess.run(
        ["git", "bundle", "verify", str(C.BACKUP / latest["bundle"])],
        cwd=C.ROOT,
        check=True,
        capture_output=True,
    )
    inventory = migration["files"]
    assert {
        str(path.relative_to(OLD)) for path in OLD.rglob("*") if path.is_file()
    } == set(inventory)
    substitutions = []
    for relative, identity in inventory.items():
        source = OLD / relative
        assert not source.is_symlink() and C.sha(source) == identity["sha256"]
        target = C.BACKUP / relative
        if relative == "PUBLICATION155.jsonl":
            assert target.read_bytes().startswith(source.read_bytes())
        elif target.is_file():
            assert C.sha(target) == identity["sha256"]
        else:
            previous = [row for row in rows if row["bundle"] == relative]
            assert (
                len(previous) == 1 and previous[0]["bundle_sha"] == identity["sha256"]
            )
            subprocess.run(
                [
                    "git",
                    "merge-base",
                    "--is-ancestor",
                    previous[0]["head"],
                    latest["head"],
                ],
                cwd=C.ROOT,
                check=True,
            )
            assert relative in latest["removed"]
            substitutions.append(
                {"old_bundle": relative, "covered_by": latest["bundle"]}
            )
    shutil.rmtree(OLD)
    assert not OLD.exists()
    C.write(
        C.D / "STORAGE_DUPLICATE_CLEANUP155.json",
        {
            "schema": "origin155_verified_duplicate_cleanup/v1",
            "removed_path": str(OLD),
            "verified_files": len(inventory),
            "verified_logical_bytes": migration["bytes_verified"],
            "covered_bundle_substitutions": substitutions,
            "new_head": latest["head"],
            "new_manifest_sha256": latest["manifest_sha"],
            "source_sha256": C.sha(__file__),
            "all_raw_cas_and_historical_manifests_preserved": True,
        },
    )
    print("DUPLICATE155_CLEANUP_COMPLETE", len(inventory), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("migrate", "cleanup", "checkpoint"))
    parser.add_argument("stage", nargs="?")
    parser.add_argument("note", nargs="?")
    args = parser.parse_args()
    if args.action == "migrate":
        migrate()
    elif args.action == "cleanup":
        cleanup_old()
    else:
        assert args.stage and args.note
        preseed_parent_objects()
        C.checkpoint(args.stage, args.note)
