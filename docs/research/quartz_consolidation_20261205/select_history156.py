#!/usr/bin/env python3
"""Select compact historical Quartz evidence; never delete or alter input trees.

An explicit inventory controls scope. Git tracked history belongs in the all-refs
bundle. This selector preserves unique source changes and research summaries,
while recording retirement of old raw traces/builds/models separately.
"""

import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time

MAIN = Path("/home/cosmosapjw/Dropbox/personal_projects/quartz")
RESEARCH = Path("/home/cosmosapjw/quantum/research")
LIVE_ENV = RESEARCH / "quartz_p2_env_20261201"
CURRENT = RESEARCH / "quartz_origin156_amortized_memory_20261205"
PROTECTED = {
    CURRENT,
    LIVE_ENV,
    RESEARCH / "quartz_origin156_amortized_memory_run_20261205",
    RESEARCH / "quartz_origin156_operations_20261205",
    RESEARCH / "quartz_origin156_backup_hot_20261205",
    RESEARCH / "quartz_origin156_backup_hot_20261205_operations",
}
EXPLICIT_ENGINE_ROOTS = {
    RESEARCH / "rapfi_250615_quartz_bridge_20261125",
    RESEARCH / "rapfi_250615_quartz_bridge_build_20261125",
}
CACHE_PARTS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    "venv",
    ".venv",
    "site-packages",
    "target",
    "target_ext",
    "target_m1",
    "build",
    "dist",
    ".fingerprint",
    "incremental",
    "deps",
}
RAW_PARTS = {
    "logs",
    "log",
    "gradients",
    "teachers",
    "models",
    "candidate_steps",
    "candidates_steps",
    "checkpoints",
    "frozen_models",
    "epoch_models",
    "games",
    "pairs",
    "cells",
    "queries",
    "responses",
    "rollouts",
    "traces",
}
SOURCE_EXT = {
    ".py",
    ".rs",
    ".sh",
    ".bash",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".f",
    ".f90",
    ".f95",
    ".wl",
    ".wls",
    ".m",
    ".md",
    ".rst",
    ".toml",
    ".yaml",
    ".yml",
    ".tex",
    ".bib",
    ".ipynb",
    ".patch",
    ".diff",
    ".ini",
    ".cfg",
}
STRUCTURED_EXT = {".json", ".csv", ".tsv", ".txt", ".jsonl"}
MARKERS = (
    "RESULT",
    "REPORT",
    "SUMMARY",
    "VERDICT",
    "ANALYSIS",
    "AUDIT",
    "FAILURE",
    "COUNTEREXAMPLE",
    "CONTRACT",
    "PROOF",
    "THEOREM",
    "DRIFT",
    "HARNES",
    "MUTATION",
    "REGISTRY",
    "CANDIDATE",
    "FREEZE",
    "PLAN",
    "MANIFEST",
    "RECEIPT",
    "PROVENANCE",
    "SOURCE",
    "DEPENDENC",
    "CHECK",
    "VALID",
    "BOUND",
    "STATUS",
    "NEXT",
    "ADMISSION",
    "CREDIT",
    "DECISION",
    "STAT",
    "FINAL",
)
ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0")


def snap(path):
    s = path.lstat()
    return dict(
        dev=s.st_dev,
        ino=s.st_ino,
        bytes=s.st_size,
        mtime_ns=s.st_mtime_ns,
        ctime_ns=s.st_ctime_ns,
        mode=stat.S_IMODE(s.st_mode),
        file_type=stat.S_IFMT(s.st_mode),
        nlink=s.st_nlink,
        allocated_bytes=s.st_blocks * 512,
    )


def git(root, *args):
    p = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", *args],
        cwd=root,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
    )
    if p.returncode:
        raise RuntimeError((str(root), args, p.returncode, p.stderr.decode()[:2000]))
    return p.stdout


def write_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def json_bytes(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def decision(relative, size, explicit_dirty=False, p2=False):
    parts = relative.parts
    lower = tuple(x.lower() for x in parts)
    suffix = relative.suffix.lower()
    if any(x in CACHE_PARTS or x.startswith("target_") for x in parts):
        return False, "regenerable_build_or_cache"
    if explicit_dirty and (
        suffix in SOURCE_EXT or relative.name in {"Makefile", "CMakeLists.txt"}
    ):
        return True, "unpublished_source_or_document"
    if explicit_dirty and parts[0] == "docs" and suffix in STRUCTURED_EXT:
        return True, "unpublished_structured_research_evidence"
    if suffix in SOURCE_EXT:
        return True, "historical_source_or_document"
    if relative.name in {
        "Makefile",
        "CMakeLists.txt",
        "Cargo.lock",
        "requirements.txt",
        "LICENSE",
        "COPYING",
    }:
        return True, "source_build_or_license_contract"
    if (
        p2
        and relative.parts[0] == "results_p2"
        and suffix in STRUCTURED_EXT
        and size <= 16 * 1024**2
    ):
        return True, "unpublished_p2_structured_evidence"
    if suffix in STRUCTURED_EXT and size <= 8 * 1024**2:
        if any(x in RAW_PARTS for x in lower):
            return False, "superseded_raw_observation_or_model_input"
        name = relative.name.upper()
        if suffix == ".jsonl":
            keep = name.startswith(
                (
                    "DRIFT",
                    "STAGE",
                    "MATHHARNESS",
                    "HARNESS",
                    "REGISTRY",
                    "CREDIT",
                    "FAILURE",
                    "ADMISSION",
                )
            )
        else:
            keep = (
                name.startswith(MARKERS)
                or name.endswith(".MANIFEST.JSON")
                or suffix in {".csv", ".tsv"}
                or (len(parts) == 1 and size <= 64 * 1024)
            )
        if keep:
            return True, "historical_structured_summary"
    if suffix in {".log", ".stderr", ".err", ".out"} and size <= 1024**2:
        if any(
            m in relative.name.upper()
            for m in ("FAIL", "ERROR", "ENV", "FINAL", "TEST")
        ):
            return True, "small_failure_environment_or_final_log"
    return False, "retired_raw_or_superseded_artifact"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--inventory-sha256", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    invpath = Path(args.inventory)
    raw = invpath.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.inventory_sha256
    inv = json.loads(raw)
    output = Path(args.output)
    assert output.is_absolute() and not output.exists()
    assert output.parent.is_dir()
    output.mkdir(mode=0o700)
    selected, links, disposition, roots, patches, errors = [], [], [], [], [], []
    seen = set()
    counts = collections.Counter()
    size_by_reason = collections.Counter()
    start = time.time()

    def add(path, arc, role):
        if str(path) in seen:
            return
        s = snap(path)
        assert s["file_type"] == stat.S_IFREG
        seen.add(str(path))
        selected.append(
            dict(source=str(path), archive_path=arc, role=role, expected_stat=s)
        )
        counts["selected"] += 1
        size_by_reason[role] += s["bytes"]

    def inspect(path, root, label, explicit_dirty=False, p2=False):
        s = snap(path)
        rel = path.relative_to(root)
        if s["file_type"] == stat.S_IFLNK:
            links.append(
                dict(
                    path=str(path),
                    target=os.readlink(path),
                    identity=s,
                    action="metadata_only_no_follow_or_recreation",
                )
            )
            return
        if s["file_type"] != stat.S_IFREG:
            if s["file_type"] != stat.S_IFDIR:
                disposition.append(
                    dict(path=str(path), identity=s, reason="nonregular_not_archived")
                )
            return
        keep, why = decision(rel, s["bytes"], explicit_dirty, p2)
        if keep:
            add(path, "history/" + label + "/" + str(rel), why)
        else:
            disposition.append(dict(path=str(path), identity=s, reason=why))
            counts[why] += 1
            size_by_reason[why] += s["bytes"]

    def walk(root, label, p2=False):
        initial = root.lstat()
        if not stat.S_ISDIR(initial.st_mode):
            inspect(root, root.parent, label, p2=p2)
            return
        for folder, dirs, files in os.walk(root, followlinks=False):
            folder = Path(folder)
            for name in list(dirs):
                p = folder / name
                s = p.lstat()
                if stat.S_ISLNK(s.st_mode):
                    links.append(
                        dict(
                            path=str(p),
                            target=os.readlink(p),
                            identity=snap(p),
                            action="metadata_only_no_follow_or_recreation",
                        )
                    )
                    dirs.remove(name)
                elif s.st_dev != initial.st_dev:
                    raise RuntimeError("nested filesystem: " + str(p))
                elif name in CACHE_PARTS or name.startswith("target_"):
                    disposition.append(
                        dict(
                            path=str(p),
                            identity=snap(p),
                            reason="regenerable_build_or_cache_subtree",
                        )
                    )
                    counts["regenerable_build_or_cache_subtree"] += 1
                    dirs.remove(name)
            for name in files:
                inspect(folder / name, root, label, p2=p2)

    registered = {Path(x["worktree"]): x for x in inv["registered_worktrees"]}
    for i, row in enumerate(inv["roots"]):
        path = Path(row["path"])
        klass = row["inventory_class"]
        if path in PROTECTED or klass in {
            "external_previous_backup",
            "standalone_python_environment",
        }:
            roots.append(
                dict(
                    path=str(path),
                    action="not_selected_here",
                    reason="protected_or_backup_or_environment",
                )
            )
            continue
        if (
            path != MAIN
            and path not in EXPLICIT_ENGINE_ROOTS
            and not (path.parent == RESEARCH and path.name.startswith("quartz_"))
        ):
            raise RuntimeError("unexpected scope: " + str(path))
        if not path.exists() and not path.is_symlink():
            errors.append(dict(path=str(path), error="inventory_path_disappeared"))
            continue
        roots.append(dict(path=str(path), identity=snap(path), inventory_class=klass))
        if klass == "standalone_build_named":
            disposition.append(
                dict(
                    path=str(path),
                    identity=snap(path),
                    reason="regenerable_build_subtree",
                )
            )
            continue
        label = "main" if path == MAIN else path.name
        if path in registered:
            head = git(path, "rev-parse", "HEAD").decode().strip()
            status = git(
                path, "status", "--porcelain=v1", "-z", "--untracked-files=all"
            )
            for kind, argv in [
                ("unstaged", ("diff", "--binary", "HEAD")),
                ("staged", ("diff", "--cached", "--binary")),
            ]:
                patch = git(path, *argv)
                if patch:
                    dst = output / "private_overlays" / label / (kind + ".patch")
                    record = write_once(dst, patch)
                    add(
                        dst,
                        "private_overlays/" + label + "/" + dst.name,
                        "unpublished_git_delta",
                    )
                    patches.append(
                        dict(worktree=str(path), head=head, kind=kind, **record)
                    )
            meta = dict(
                worktree=str(path),
                head=head,
                status_hex=status.hex(),
                original_registry_entry=registered[path],
            )
            dst = output / "private_overlays" / label / "GIT_STATUS.json"
            write_once(dst, json_bytes(meta))
            add(
                dst,
                "private_overlays/" + label + "/GIT_STATUS.json",
                "unpublished_git_metadata",
            )
            changed = git(path, "diff", "--name-only", "-z", "HEAD").split(b"\0")
            untracked = git(
                path, "ls-files", "--others", "--exclude-standard", "-z"
            ).split(b"\0")
            for item in set(changed + untracked):
                if not item:
                    continue
                rel = Path(os.fsdecode(item))
                assert not rel.is_absolute() and ".." not in rel.parts
                child = path / rel
                if child.exists() or child.is_symlink():
                    inspect(
                        child,
                        path,
                        label,
                        explicit_dirty=True,
                        p2=(path.name == "quartz_p2_native_20261201"),
                    )
            if path == MAIN:
                for name in ("results", "artifacts", "tmp"):
                    child = path / name
                    if child.exists():
                        assert not git(path, "ls-files", "-z", "--", name)
                        walk(child, "main/" + name)
        else:
            walk(path, label)
        if i % 20 == 0:
            print(
                json.dumps(
                    dict(
                        roots=i + 1,
                        selected=len(selected),
                        retired_records=len(disposition),
                    )
                ),
                flush=True,
            )

    if errors:
        raise RuntimeError(errors)
    selected.sort(key=lambda x: x["archive_path"])
    assert len({x["archive_path"] for x in selected}) == len(selected)
    links_raw = json_bytes(links)
    write_once(output / "SYMLINK_METADATA156.json", links_raw)
    add(
        output / "SYMLINK_METADATA156.json",
        "history/SYMLINK_METADATA156.json",
        "link_provenance_only",
    )
    retired_path = output / "RETIRED_HISTORY156.jsonl.gz"
    with retired_path.open("xb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=6, mtime=0) as gz:
            for row in disposition:
                gz.write(
                    (
                        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                    ).encode()
                )
        f.flush()
        os.fsync(f.fileno())
    add(
        retired_path,
        "history/RETIRED_HISTORY156.jsonl.gz",
        "retirement_scope_and_metadata",
    )
    plan = dict(
        schema="quartz_historical_retention_selection/v1",
        status="selected_not_archived_or_deleted",
        inventory_sha256=args.inventory_sha256,
        elapsed_seconds=time.time() - start,
        sources=selected,
        roots=roots,
        patches=patches,
        counts=dict(counts),
        bytes_by_reason=dict(size_by_reason),
        symlinks_metadata_only=len(links),
        retired_records=len(disposition),
        retained_logical_bytes=sum(x["expected_stat"]["bytes"] for x in selected),
        limits=[
            "Tracked Git content requires independent all-refs bundle.",
            "Old raw traces, checkpoints and numerical arrays outside selected summaries are intentionally retired.",
            "No source file or directory was deleted or changed by this selector.",
            "Current156 source/RUN/backup and live Python environment are excluded here.",
        ],
    )
    write_once(output / "HISTORY_SELECTION156.json", json_bytes(plan))
    print(
        json.dumps(
            {k: v for k, v in plan.items() if k not in {"sources", "roots", "patches"}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
