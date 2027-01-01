#!/usr/bin/env python3
"""Assemble explicit curated archive and cleanup requests; execute neither.

Run only after original156 operational closure and active materialization.
Large source payloads are not rehashed here: the original archive command must
verify every selected byte. Cleanup's separate command performs its fresh tree
seal and independent archive/runtime gates. Writes stay in a new --output.
"""

from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import time

BASE = Path("/home/cosmosapjw/quantum/research")
PRIMARY = Path("/home/cosmosapjw/Dropbox/personal_projects/quartz")
CURRENT = BASE / "quartz_origin156_amortized_memory_20261205"
DATA = BASE / "quartz_origin156_amortized_memory_run_20261205"
OPS = BASE / "quartz_origin156_operations_20261205"
EXTERNAL = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"
)
EXTERNAL155 = EXTERNAL.with_name("quartz_origin155_causal_memory_backups")
PROBE = EXTERNAL.with_name("quartz_origin156_fs_probe_20261205")
HOT = BASE / "quartz_origin156_backup_hot_20261205"
HOTOPS = BASE / "quartz_origin156_backup_hot_20261205_operations"
LIVE_ENV = BASE / "quartz_p2_env_20261201"
UV_PYTHON = Path("/home/cosmosapjw/.local/share/uv/python")
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
CACHES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
CONTEXT = "QUARTZ_CLAUE_SCIENTIST_AGENT_CONTEXT.md"
ENGINE_ROOTS = {
    "rapfi_250615_quartz_bridge_20261125",
    "rapfi_250615_quartz_bridge_build_20261125",
}
ENVIRONMENT_FILES = {
    "REPRODUCIBLE_ENVIRONMENT156.json": (
        "057a39550d1e7bc0f8f7600f7e3b156b863545731e934b64b49cda9222b25d8c",
        2982,
    ),
    "requirements-retained156.txt": (
        "5f235e3a14b457ece4a631ae57c5a3f506eb9a6d1ae478dc5f69939c8fa0da37",
        324,
    ),
}
AUXILIARY_SHA = "6594df5116574fc1b7ac8ad395037167287ad2e000fd5fb6195777b17216dc24"
AUXILIARY_ROOTS = [
    Path(x)
    for x in (
        "/home/cosmosapjw/Dropbox/FRG_Quartz_MCTS_and_Metacontrol.pdf",
        "/home/cosmosapjw/Dropbox/QUARTZ_FRG_THEORY_HANDOFF_20261130.zip",
        "/home/cosmosapjw/storage_cleanup_20261205_workstation/disk_cleanup_quartz_targets_audit_20261205.json",
        "/tmp/disk_cleanup_quartz_targets_audit_20261205.json",
        "/home/cosmosapjw/storage_cleanup_20261202_round7_worktree_metadata/quartz_multigame_decomp_20261130",
    )
]


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(value, length=64):
    need(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{" + str(length) + "}", value),
        "invalid digest",
    )
    return value


def relative(value):
    need(
        isinstance(value, str) and value and "\\" not in value and "\x00" not in value,
        "invalid relative path",
    )
    p = PurePosixPath(value)
    need(
        not p.is_absolute()
        and str(p) == value
        and ".." not in p.parts
        and value != ".",
        "noncanonical relative path",
    )
    return value


def absolute(value, leaf_link=False):
    p = Path(value)
    need(
        p.is_absolute() and str(p) == os.path.normpath(str(p)) and "\n" not in str(p),
        "canonical absolute path required",
    )
    need(p.parent.resolve(strict=True) == p.parent, "symlink parent refused: " + str(p))
    need(leaf_link or not p.is_symlink(), "symlink leaf refused: " + str(p))
    return p


def inside(p, root):
    return p == root or root in p.parents


def disjoint(a, b):
    return not inside(a, b) and not inside(b, a)


def stamp(s):
    return dict(
        dev=s.st_dev,
        ino=s.st_ino,
        bytes=s.st_size,
        mode=stat.S_IMODE(s.st_mode),
        file_type=stat.S_IFMT(s.st_mode),
        mtime_ns=s.st_mtime_ns,
        ctime_ns=s.st_ctime_ns,
        nlink=s.st_nlink,
        allocated_bytes=s.st_blocks * 512,
    )


def regular(path):
    p = absolute(path)
    s = stamp(p.lstat())
    need(
        s["file_type"] == stat.S_IFREG and not s["mode"] & 0o6000,
        "regular non-setid source required: " + str(p),
    )
    return p, s


def read_file(path):
    p, before = regular(path)
    with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        need(stamp(os.fstat(f.fileno())) == before, "input changed before open")
        raw = f.read()
        need(stamp(os.fstat(f.fileno())) == before, "input changed during read")
    need(stamp(p.lstat()) == before, "input path changed during read")
    return raw, dict(
        path=str(p),
        sha256=digest(raw),
        bytes=len(raw),
        mode=before["mode"],
        stat=before,
    )


def strict_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            need(key not in out, "duplicate JSON key")
            out[key] = value
        return out

    def bad(value):
        raise RuntimeError("nonfinite JSON: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def load(path, expected=None):
    raw, identity = read_file(path)
    need(
        expected is None or identity["sha256"] == pin(expected),
        "input SHA differs: " + str(path),
    )
    return strict_json(raw), identity


def write_new(path, value):
    raw = encoded(value)
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb"
    ) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    actual, identity = read_file(path)
    need(actual == raw, "new JSON readback differs")
    return identity


def git(repo, *args):
    r = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-C", str(repo), *args],
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return r.stdout.decode().strip()


def worktrees(repo):
    out = {}
    for block in git(repo, "worktree", "list", "--porcelain").split("\n\n"):
        row = dict(
            line.split(" ", 1) if " " in line else (line, "")
            for line in block.splitlines()
        )
        if row:
            out[row["worktree"]] = row
    return out


class Files:
    def __init__(self):
        self.by_source, self.by_name, self.aliases = {}, {}, []

    def add(
        self,
        source,
        archive_path,
        role,
        sha256=None,
        size=None,
        mode=None,
        expected_stat=None,
    ):
        p, now = regular(source)
        name = relative(archive_path)
        need(
            name != "MANIFEST156.json" and name.split("/")[0] != "_verification_git156",
            "reserved archive path",
        )
        need(isinstance(role, str) and role, "archive role required")
        if sha256 is not None:
            pin(sha256)
        for key, value in (("bytes", size), ("mode", mode)):
            need(
                value is None or now[key] == value,
                "selected file metadata differs: " + str(p) + "/" + key,
            )
        for key in ("dev", "ino", "bytes", "mode", "file_type", "mtime_ns"):
            if expected_stat and key in expected_stat:
                need(
                    now[key] == expected_stat[key],
                    "prior selection identity differs: " + str(p) + "/" + key,
                )
        if str(p) in self.by_source:
            row = self.by_source[str(p)]
            need(row["expected_stat"] == now, "source changed between selections")
            need(
                not row.get("sha256") or sha256 is None or row["sha256"] == sha256,
                "duplicate source digest conflict",
            )
            if sha256:
                row["sha256"] = sha256
            need(
                name not in self.by_name or self.by_name[name] is row,
                "archive alias collision",
            )
            self.by_name[name] = row
            self.aliases.append(
                dict(
                    source=str(p),
                    requested_archive_path=name,
                    retained_archive_path=row["archive_path"],
                    role=role,
                )
            )
            return row
        need(name not in self.by_name, "duplicate archive path: " + name)
        row = dict(source=str(p), archive_path=name, role=role, expected_stat=now)
        if sha256:
            row["sha256"] = sha256
        self.by_source[str(p)] = self.by_name[name] = row
        return row

    def supplied(self, rows, allowed):
        need(isinstance(rows, list), "explicit selection list required")
        for row in rows:
            p = absolute(row["source"])
            need(
                any(inside(p, root) for root in allowed),
                "selected source outside its explicit inventory",
            )
            need(
                ".git" not in p.parts,
                "Git object store belongs only in all-refs bundle",
            )
            self.add(
                p,
                row["archive_path"],
                row["role"],
                row.get("sha256"),
                row.get("bytes"),
                expected_stat=row.get("expected_stat"),
            )

    def finish(self):
        names = set(self.by_name)
        for name in names:
            need(
                not any(
                    str(p) in names
                    for p in PurePosixPath(name).parents
                    if str(p) != "."
                ),
                "archive file/prefix collision",
            )
        return sorted(self.by_source.values(), key=lambda x: x["archive_path"])


def walk_regular(root):
    need(root.is_dir() and not root.is_symlink(), "regular directory required")
    for folder, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            need(
                not (Path(folder) / name).is_symlink(),
                "symlink directory refused in retained tree",
            )
        for name in files:
            p, _ = regular(Path(folder) / name)
            yield p


def add_active(files, active, index, c10):
    needed = {r["path"]: r for r in index["active_data"]}
    need(len(needed) == len(index["active_data"]), "duplicate active index path")
    pinned_controls = {}
    for key in ("runtime_retention", "exclusion_projection"):
        row = index[key]
        pinned_controls[relative(row["relative_to_dependency_index"])] = row
    found = set()
    for source in sorted(walk_regular(active)):
        name = source.relative_to(active).as_posix()
        if name.startswith("data/"):
            rel = name[5:]
            need(rel in needed, "unindexed active data file")
            row = needed[rel]
            check_c10(row, c10)
            files.add(
                source,
                "active156/" + name,
                "active_runtime_and_next157_data",
                row["sha256"],
                row["bytes"],
                row["mode"],
            )
            found.add(rel)
        else:
            _, identity = read_file(source)
            if name in pinned_controls:
                expected = pinned_controls[name]
                need(
                    all(identity[k] == expected[k] for k in ("sha256", "bytes"))
                    and (
                        "mode" not in expected or identity["mode"] == expected["mode"]
                    ),
                    "active control-file pin differs",
                )
            files.add(
                source,
                "active156/" + name,
                "active_dependency_index_and_receipt",
                identity["sha256"],
                identity["bytes"],
                identity["mode"],
            )
    need(found == set(needed), "missing active dependency")
    need(
        all(str(active / p) in files.by_source for p in pinned_controls),
        "missing pinned active control file",
    )


def check_c10(row, c10):
    name = relative(row["path"])
    need(
        row.get("scope") == "data" and c10["data"].get(name) == row["sha256"],
        "C10 data digest mismatch",
    )
    meta = c10["data_meta"][name]
    need(
        row["bytes"] == meta["bytes"]
        and row["mode"] == meta["mode"]
        and meta["restore_type"] == "regular_file_from_verified_bytes",
        "C10 data mode/size mismatch",
    )


def validate_original_closure(value):
    old = (value.get("schema"), value.get("status")) == (
        "origin156_final_operational_closure/v1",
        "twenty_stages_published_external_restore_verified_duplicates_removed",
    )
    ssd = (value.get("schema"), value.get("status")) == (
        "origin156_ssd_operational_closure/v1",
        "twenty_stages_published_ssd_restore_verified_usb_copy_incomplete",
    )
    need(old or ssd, "original operational closure incomplete")
    if ssd:
        media = value.get("backup_media", {})
        need(
            media.get("checkpoint_path") == str(HOT)
            and media.get("independent_physical_device") is False
            and media.get("usb_completion") is False,
            "SSD media contract differs",
        )
        need(
            value.get("pinned_full_restore_verified") is True
            and value.get("source_pins", {}).get("restore156.py", {}).get("sha256")
            == "afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0",
            "original pinned SSD restore missing",
        )
        need(
            value.get("recovery_evidence", {})
            .get("STOP_V3_VERIFIED156.json", {})
            .get("sha256")
            == "3b75746c111b71177812d982512d9cc532c07e6131fa8e3143610790298525e7",
            "exact stopped USB writer evidence missing",
        )
        need(
            value.get("immutable_legacy_STATE", {}).get("sha256")
            == "eeed6b94e2a2cb14dbfa416be62eec08b0c737173603b931a705e66630a36df2"
            and value.get("storage_policy", {}).get("declaration", {}).get("protocol")
            == "origin156_explicit_same_device_ssd_checkpoint/v1",
            "explicit SSD/legacy STATE protocol missing",
        )
        restored = value.get("restored", {})
        need(
            restored.get("paths", 0) > 0
            and restored["paths"]
            == restored.get("file_modes_and_sizes_verified")
            == restored.get("post_probe_paths_verified"),
            "SSD full path/mode/post-probe coverage missing",
        )
        need(
            value.get("actual_candidates") == 20
            and value.get("actual_empirical_events") == 9
            and len(value.get("final_weights", {})) == 20,
            "SSD scientific closure census differs",
        )
    need(
        value.get("publication_stages") == value.get("drift_watchdog_stages") == 20
        and value.get("stage_order") == ORDER,
        "original20 stage/drift coverage",
    )
    need(
        all(
            value.get(k) is True
            for k in (
                "git_remote_head_verified",
                "git_worktree_clean",
                "parent_worktree_unchanged",
            )
        ),
        "original Git closure incomplete",
    )
    need(
        all(
            value.get("restored", {}).get(k) == "implementation_verified"
            for k in ("native_status", "external_status")
        ),
        "original restore probes incomplete",
    )
    return (
        "promoted_SSD_same_device_USB_incomplete"
        if ssd
        else "original_external_restore_and_duplicate_cleanup"
    )


def add_auxiliary(files, value, authorities):
    need(
        value.get("schema") == "quartz_auxiliary_scope156/v1"
        and value.get("cross_project_MQFT_zip_left_in_place") is True
        and len(value.get("sources", [])) == 6,
        "exact six auxiliary payloads required",
    )
    seen = {}
    for i, row in enumerate(value["sources"]):
        p = absolute(row["source"])
        need(
            any(inside(p, root) for root in AUXILIARY_ROOTS),
            "auxiliary payload outside exact five roots",
        )
        _, ident = read_file(p)
        need(
            all(ident[k] == row[k] for k in ("sha256", "bytes", "mode")),
            "auxiliary payload differs from pinned selection",
        )
        need(
            all(
                ident["stat"][k] == row["expected_stat"][k]
                for k in ("dev", "ino", "bytes", "mode", "file_type", "mtime_ns")
            ),
            "auxiliary source identity changed",
        )
        authorities["auxiliary_source_" + str(i)] = ident
        name = "auxiliary156/" + p.name
        if ident["sha256"] in seen:
            previous = seen[ident["sha256"]]
            need(
                ident["bytes"] == previous["expected_stat"]["bytes"],
                "auxiliary duplicate byte count differs",
            )
            files.aliases.append(
                dict(
                    source=str(p),
                    requested_archive_path=name,
                    retained_archive_path=previous["archive_path"],
                    role="exact_duplicate_auxiliary_payload_in_index",
                    verified_identity=ident,
                )
            )
        else:
            seen[ident["sha256"]] = files.add(
                p,
                name,
                "unique_auxiliary_theory_or_audit",
                ident["sha256"],
                ident["bytes"],
                ident["mode"],
                row["expected_stat"],
            )


def cleanup_request(
    inv, sibling, repo, active, ops, old_data, external, registered, output
):
    mqft = [Path(r["path"]) for r in inv.get("mqft_quartz_top_level_only", [])]
    protected = [repo / ".git", LIVE_ENV, UV_PYTHON, ops, active, output, *mqft]
    records, dispositions = {}, []

    def add(value, reason, identity=None):
        p = absolute(value, leaf_link=True)
        if p == repo or p in repo.parents or any(not disjoint(p, q) for q in protected):
            dispositions.append(dict(path=str(p), action="protected", reason=reason))
            return
        if not os.path.lexists(p):
            dispositions.append(
                dict(path=str(p), action="already_absent_not_requested", reason=reason)
            )
            return
        s = stamp(p.lstat())
        for key, want in (identity or {}).items():
            need(
                s[key] == want,
                "cleanup root inventory identity differs: " + str(p) + "/" + key,
            )
        if inside(p, repo):
            generated = any(
                inside(p, repo / name)
                for name in ("results", "artifacts", "tmp", "target")
            )
            need(
                generated or p.name in CACHES or p == repo / CONTEXT,
                "primary source cannot be requested for cleanup",
            )
        kind = (
            "worktree"
            if str(p) in registered
            else {
                stat.S_IFDIR: "directory",
                stat.S_IFREG: "file",
                stat.S_IFLNK: "symlink",
            }.get(s["file_type"])
        )
        need(
            kind is not None and (kind != "worktree" or s["file_type"] == stat.S_IFDIR),
            "unsupported cleanup root type",
        )
        records[str(p)] = dict(
            path=str(p),
            kind=kind,
            reason=reason,
            identity={
                k: s[k]
                for k in (
                    ("dev", "ino", "file_type", "mode", "bytes", "mtime_ns")
                    if kind == "file"
                    else ("dev", "ino", "file_type", "mode")
                )
            },
        )

    for row in inv["roots"]:
        p = Path(row["path"])
        allowed = (
            p == repo
            or (
                p.parent == BASE
                and (p.name.startswith("quartz_") or p.name in ENGINE_ROOTS)
            )
            or p == EXTERNAL155
        )
        need(allowed, "original inventory root outside fixed Quartz scope: " + str(p))
        identity = dict(
            dev=row["dev"],
            ino=row["root_inode"],
            file_type=stat.S_IFMT(row["start_mode"]),
        )
        add(
            p,
            "retire_original_inventory_after_curated_archive_and_runtime_gates",
            identity,
        )
    for row in sibling["roots"]:
        p = Path(row["path"])
        need(
            p.parent == repo.parent and p.name.startswith("quartz_"),
            "sibling root outside explicit backup scope",
        )
        add(
            p,
            "retire_superseded_sibling_backup_after_unique_receipt_retention",
            dict(dev=row["dev"], ino=row["ino"]),
        )
    for row in inv.get("build_env_cache_candidates", []):
        p = Path(row["path"])
        if inside(p, repo) and p.name in CACHES:
            add(p, "regenerable_primary_cache")
    for name in ("results", "artifacts", "tmp", "target"):
        need(
            not git(repo, "ls-files", "--", name),
            "tracked file in generated primary subtree",
        )
        add(
            repo / name, "regenerable_primary_artifacts_with_selected_history_preserved"
        )
    add(repo / CONTEXT, "private_context_retained_by_history_selection")
    for p in (old_data, external, EXTERNAL, EXTERNAL155, PROBE, HOT, HOTOPS, CURRENT):
        add(
            p,
            "original156_closed_or_previous_backup_superseded_by_verified_curated_subset",
        )
    for p in AUXILIARY_ROOTS:
        add(p, "exact_auxiliary_theory_audit_scope_preserved_in_curated_archive")
    # An ancestor is requested once. Never hide a registered worktree inside it.
    chosen = []
    for row in sorted(
        records.values(), key=lambda r: (len(Path(r["path"]).parts), r["path"])
    ):
        parent = next(
            (r for r in chosen if inside(Path(row["path"]), Path(r["path"]))), None
        )
        if parent:
            need(
                row["kind"] != "worktree",
                "registered worktree nested inside another cleanup root",
            )
            dispositions.append(
                dict(
                    path=row["path"],
                    action="covered_by_explicit_ancestor",
                    ancestor=parent["path"],
                )
            )
            continue
        chosen.append(row)
    current = str(CURRENT)
    chosen.sort(key=lambda r: (r["path"] == current, r["path"]))
    need(
        set(registered) - {str(repo)}
        <= {r["path"] for r in chosen if r["kind"] == "worktree"},
        "registered worktree missing from explicit cleanup census",
    )
    return dict(
        schema="origin156_cleanup_request/v1",
        paths=chosen,
        protected_roots=sorted(str(p) for p in protected),
        allow_closed156_retirement=True,
        policy="Request only; fresh metadata seal, original closure, independently restored archive and fresh46 runtime gates remain mandatory.",
        dispositions=dispositions,
        recursive_metadata_scan_performed=False,
        deletion_performed=False,
    )


def assemble(args):
    repo, active, ops = absolute(args.repo), absolute(args.active), absolute(args.ops)
    old_data, external, output = (
        absolute(args.original_data),
        absolute(args.external156),
        absolute(args.output),
    )
    need(
        repo == PRIMARY and old_data == DATA and ops == OPS,
        "fixed156 source/operations roots required",
    )
    need(
        repo.is_dir() and active.is_dir() and ops.is_dir(), "required directory missing"
    )
    need(
        all(disjoint(output, p) for p in (repo, active, old_data, external)),
        "output overlaps source tree",
    )
    need(
        not os.path.lexists(output) and output.parent.is_dir(),
        "fresh output directory required",
    )
    head = pin(args.repo_head, 40)
    need(git(repo, "rev-parse", "HEAD") == head, "maintenance HEAD mismatch")
    registered = worktrees(repo)
    authorities = {}

    def document(name, path, expected=None):
        value, identity = load(path, expected)
        authorities[name] = identity
        return value

    c10 = document("original_C10_manifest", args.c10_manifest, args.c10_sha256)
    need(
        c10["stage"] == "C10"
        and c10["data_meta_schema"] == "origin156_run_file_metadata/v1",
        "original final C10 manifest required",
    )
    need(set(c10["data"]) == set(c10["data_meta"]), "C10 metadata coverage differs")
    need(
        git(repo, "rev-parse", pin(c10["head"], 40) + "^{tree}") == c10["tree"],
        "C10 tree mismatch",
    )
    git(repo, "merge-base", "--is-ancestor", c10["head"], head)
    inv = document("original_inventory", args.inventory, args.inventory_sha256)
    history = document(
        "history_selection", args.history_selection, args.history_selection_sha256
    )
    sibling = document(
        "sibling_backups", args.sibling_backups, args.sibling_backups_sha256
    )
    legacy = document("legacy_unique", args.legacy_unique, args.legacy_unique_sha256)
    auxiliary = document("auxiliary_scope", args.auxiliary_scope, AUXILIARY_SHA)
    index = document("active_index", active / "NEXT157_DEPENDENCY_INDEX.json")
    bundle = document("bundle_receipt", args.bundle_receipt, args.bundle_receipt_sha256)
    need(
        inv.get("schema") == "origin156_quartz_consolidation_inventory/v1",
        "original inventory schema",
    )
    need(
        history.get("schema") == "quartz_historical_retention_selection/v1"
        and history.get("status") == "selected_not_archived_or_deleted",
        "history selection schema/status",
    )
    need(
        sibling.get("schema") == "quartz_sibling_backup_inventory/v1",
        "sibling inventory schema",
    )
    need(
        legacy.get("schema") == "quartz_legacy_unique_compaction/v1"
        and legacy.get("all30_payloads_verified") is True
        and len(legacy["sources"]) == 22,
        "legacy unique coverage",
    )
    need(
        index.get("schema") == "origin157_dependency_selection/v1"
        and index.get("status")
        == "active_bytes_and_import_closure_verified_no_scientific_trials",
        "active materialization incomplete",
    )
    need(
        index["maintenance_repository"]["head"] == head
        and index["original_C10"]["manifest"]["sha256"] == args.c10_sha256
        and index["original_C10"]["head"] == c10["head"]
        and index["active_data_root"] == str(active / "data"),
        "active/C10/repository binding mismatch",
    )
    need(
        bundle.get("schema") == "origin156_git_bundle/v1"
        and bundle.get("status") == "bundle_created_pending_independent_restore",
        "bundle receipt schema/status",
    )
    need(
        bundle["source"]["head"] == head
        and bundle["source"]["common_git_dir"]
        == git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir"),
        "bundle repository binding mismatch",
    )
    refs = dict(
        line.split("\0")
        for line in git(
            repo, "for-each-ref", "--format=%(refname)%00%(objectname)"
        ).splitlines()
    )
    need(refs == bundle["source"]["refs"], "Git refs changed since bundle creation")
    need(
        {r["HEAD"] for r in registered.values()}
        <= set(bundle["included_worktree_tips"]),
        "bundle missing current registered tip",
    )
    need(str(absolute(args.bundle)) == bundle["bundle"]["path"], "bundle path mismatch")
    files = Files()
    files.supplied(
        history["sources"],
        [Path(r["path"]) for r in inv["roots"]] + [Path(args.history_selection).parent],
    )
    files.supplied(
        sibling["retention_candidates"], [Path(r["path"]) for r in sibling["roots"]]
    )
    files.supplied(legacy["sources"], [Path(args.legacy_unique).parent])
    add_auxiliary(files, auxiliary, authorities)
    add_active(files, active, index, c10)
    for row in index["archive_only_data"]:
        check_c10(row, c10)
        files.add(
            old_data / relative(row["path"]),
            "evidence156/" + row["path"],
            "original_C10_structured_evidence_archive_only",
            row["sha256"],
            row["bytes"],
            row["mode"],
        )
    b = bundle["bundle"]
    files.add(
        args.bundle,
        "git/QUARTZ_ALL_REFS156.bundle",
        "git_bundle",
        b["sha256"],
        b["bytes"],
        b["mode"],
    )
    for name in (
        "original_inventory",
        "history_selection",
        "sibling_backups",
        "legacy_unique",
        "auxiliary_scope",
        "bundle_receipt",
    ):
        ident = authorities[name]
        role = (
            "git_bundle_receipt"
            if name == "bundle_receipt"
            else "private_selection_provenance"
        )
        files.add(
            ident["path"],
            "selection156/" + name + ".json",
            role,
            ident["sha256"],
            ident["bytes"],
            ident["mode"],
        )

    raw, pub_id = read_file(external / "PUBLICATION156.jsonl")
    authorities["publication"] = pub_id
    publications = [strict_json(line) for line in raw.splitlines()]
    need(
        [r["stage"] for r in publications] == ORDER,
        "original20 publications incomplete",
    )
    need(
        publications[-1]["head"] == publications[-1]["remote"] == c10["head"]
        and publications[-1]["manifest_sha"] == args.c10_sha256,
        "C10 publication mismatch",
    )
    files.add(
        pub_id["path"],
        "publication156/PUBLICATION156.jsonl",
        "historical_full_publication_ledger",
        pub_id["sha256"],
        pub_id["bytes"],
        pub_id["mode"],
    )
    for row in publications:
        name = relative(row["manifest"])
        need(
            "/" not in name and name.startswith("MANIFEST-") and name.endswith(".json"),
            "only top-level original manifests allowed",
        )
        manifest = document(
            "publication_" + row["stage"], external / name, row["manifest_sha"]
        )
        need(
            manifest["stage"] == row["stage"] and manifest["head"] == row["head"],
            "historical manifest stage/head mismatch",
        )
        ident = authorities["publication_" + row["stage"]]
        files.add(
            ident["path"],
            "publication156/" + name,
            "historical_scope_metadata_not_full_payload_retention",
            ident["sha256"],
            ident["bytes"],
            ident["mode"],
        )
    readback = document("original_readback", external / "READBACK-C10.json")
    closure = document("original_closure", external / "FINAL_CLOSURE156.json")
    need(
        readback.get("status") == "implementation_verified"
        and readback["head"] == c10["head"]
        and readback["manifest_sha256"] == args.c10_sha256,
        "original C10 restore incomplete",
    )
    storage_contract = validate_original_closure(closure)
    need(closure["head"] == c10["head"], "original closure/C10 head differs")
    if storage_contract == "promoted_SSD_same_device_USB_incomplete":
        need(external == HOT, "SSD closure must use the promoted HOT metadata")
        for key, ident in list(closure["recovery_evidence"].items()) + [
            ("SSD_PUBLICATION_COMPLETE156.json", closure["ssd_publication"])
        ]:
            p = absolute(ident["path"])
            need(inside(p, ops), "SSD recovery receipt outside OPS")
            files.add(
                p,
                "private_operations156/ssd_recovery/" + key,
                "original_SSD_recovery_authority",
                ident["sha256"],
                ident["bytes"],
                ident["mode"],
            )
        for stage in ("C06", "C07", "C08", "C09", "C10"):
            for kind, ident in closure["ssd_stage_evidence"][stage].items():
                p = absolute(ident["path"])
                need(
                    p.parent == ops / "ssd_recovery156",
                    "SSD stage evidence outside fixed recovery directory",
                )
                files.add(
                    p,
                    "private_operations156/ssd_recovery/" + p.name,
                    "original_SSD_stage_" + kind,
                    ident["sha256"],
                    ident["bytes"],
                    ident["mode"],
                )
        p = ops / "ssd_recovery156/STARTED156.json"
        document("SSD_started", p)
        ident = authorities["SSD_started"]
        files.add(
            p,
            "private_operations156/ssd_recovery/STARTED156.json",
            "original_SSD_invocation",
            ident["sha256"],
            ident["bytes"],
            ident["mode"],
        )
    for name in ("original_readback", "original_closure"):
        ident = authorities[name]
        files.add(
            ident["path"],
            "publication156/" + Path(ident["path"]).name,
            "original_full_backup_historical_verification",
            ident["sha256"],
            ident["bytes"],
            ident["mode"],
        )
    ops_closure = document("operational_closure_copy", ops / "FINAL_CLOSURE156.json")
    need(
        authorities["operational_closure_copy"]["sha256"]
        == authorities["original_closure"]["sha256"],
        "external/OPS closure bytes differ",
    )
    ci = document("final_CI", ops / "CI_FINAL_OBSERVATION156.json")
    need(
        ci["commit"] == c10["head"] and ci.get("all_observed_jobs_completed") is True,
        "final exact C10 CI observation incomplete",
    )
    ident = authorities["final_CI"]
    files.add(
        ident["path"],
        "operations156/CI_FINAL_OBSERVATION156.json",
        "exact_C10_CI_observation",
        ident["sha256"],
        ident["bytes"],
        ident["mode"],
    )
    for p in sorted((ops / "ci_final156").iterdir()):
        files.add(
            p, "operations156/ci_final156/" + p.name, "original_CI_raw_evidence_once"
        )
    need(
        re.fullmatch("[A-Za-z0-9_-]{1,80}", args.qmc_guard_session),
        "invalid QMC session",
    )
    qdir = ops / "qmc_guard156" / args.qmc_guard_session
    qplan = document("QMC_plan", qdir / "PLAN.json")
    qresult = document("QMC_result", qdir / "RESULT.json")
    need(
        qplan.get("schema") == "origin156_exact_QMC_pause_plan/v1"
        and qresult.get("schema") == "origin156_exact_QMC_pause_result/v1"
        and qplan["session"] == qresult["session"] == args.qmc_guard_session
        and qresult["plan_sha256"] == authorities["QMC_plan"]["sha256"],
        "QMC receipt binding mismatch",
    )
    for name in ("QMC_plan", "QMC_result"):
        ident = authorities[name]
        files.add(
            ident["path"],
            "private_operations156/qmc_guard156/"
            + args.qmc_guard_session
            + "/"
            + Path(ident["path"]).name,
            "private_exact_QMC_operational_evidence",
            ident["sha256"],
            ident["bytes"],
            ident["mode"],
        )
    for name in (
        "C10_CHECKPOINT_DISPATCH.json",
        "INTERRUPTED_PARTIAL_CLEANUP156.json",
        "FS_PORTABILITY_PROBE156.json",
        "FINISH_OPERATIONS_V3_156.json",
    ):
        p = ops / name
        if os.path.lexists(p):
            document("OPS_" + name, p)
            ident = authorities["OPS_" + name]
            files.add(
                p,
                "operations156/" + name,
                "selected_final_operational_receipt",
                ident["sha256"],
                ident["bytes"],
                ident["mode"],
            )
    for name, (expected_sha, expected_size) in ENVIRONMENT_FILES.items():
        p = ops / "consolidation156" / name
        _, ident = read_file(p)
        need(
            ident["sha256"] == expected_sha and ident["bytes"] == expected_size,
            "observed environment record differs",
        )
        authorities["environment_" + name] = ident
        files.add(
            p,
            "operations156/environment/" + name,
            "observed_reproducible_environment_no_install",
            ident["sha256"],
            ident["bytes"],
            ident["mode"],
        )
    rows = files.finish()
    request = cleanup_request(
        inv, sibling, repo, active, ops, old_data, external, registered, output
    )
    for ident in authorities.values():
        need(
            stamp(Path(ident["path"]).lstat()) == ident["stat"],
            "authority changed during assembly",
        )
    need(
        git(repo, "rev-parse", "HEAD") == head and worktrees(repo) == registered,
        "repository/worktree registry changed",
    )
    policy = dict(
        original_C10_head=c10["head"],
        maintenance_head=head,
        original_operational_storage_contract=storage_contract,
        retained_scope="Curated subset only; historical20 full manifests describe the former backup, not payload coverage of this archive.",
        raw_gradient_scope="8 selected P/Q student capsules and3 gate archives; no all368 numerical reaudit.",
        historical_exact_full_RUN_replay_available=False,
        no_new_scientific_trials=True,
        private_archive_contains_unpublished_work_and_QMC_process_provenance=True,
        full_selected_payload_hash_coverage_deferred_to_original_archive_command=True,
        source_aliases=files.aliases,
        external_and_OPS_closure_identical_single_payload=authorities[
            "operational_closure_copy"
        ],
        selection_authorities=authorities,
    )
    plan = dict(schema="origin156_archive_plan/v1", files=rows, policy=policy)
    output.mkdir(mode=0o700)
    results = {
        "archive_plan": write_new(output / "ARCHIVE_PLAN156.json", plan),
        "cleanup_request": write_new(output / "CLEANUP_REQUEST156.json", request),
    }
    summary = dict(
        schema="origin156_consolidation_assembly/v1",
        status="explicit_lists_created_archive_restore_and_cleanup_pending",
        pid=os.getpid(),
        source_sha256=digest(Path(__file__).read_bytes()),
        completed_unix_ns=time.time_ns(),
        outputs=results,
        archive_files=len(rows),
        archive_logical_bytes=sum(r["expected_stat"]["bytes"] for r in rows),
        cleanup_roots=len(request["paths"]),
        worktree_roots=sum(r["kind"] == "worktree" for r in request["paths"]),
        source_aliases_collapsed=len(files.aliases),
        original_inventory_roots=len(inv["roots"]),
        sibling_roots=len(sibling["roots"]),
        private_archive=True,
        all_selected_payload_bytes_hashed_here=False,
        archive_created=False,
        deleted_files=0,
        recursive_cleanup_scan=False,
        git_mutations=0,
        new_scientific_fits=0,
        new_scientific_games=0,
    )
    write_new(output / "ASSEMBLY156.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "repo",
        "repo-head",
        "active",
        "inventory",
        "c10-manifest",
        "c10-sha256",
        "history-selection",
        "sibling-backups",
        "legacy-unique",
        "bundle",
        "bundle-receipt",
        "qmc-guard-session",
        "output",
    ):
        parser.add_argument("--" + name, required=True)
    for name in (
        "inventory",
        "history-selection",
        "sibling-backups",
        "legacy-unique",
        "bundle-receipt",
    ):
        parser.add_argument("--" + name + "-sha256")
    for name, default in (
        ("original-data", DATA),
        ("external156", EXTERNAL),
        ("ops", OPS),
    ):
        parser.add_argument("--" + name, default=str(default))
    parser.add_argument(
        "--auxiliary-scope",
        default=str(OPS / "consolidation156/AUXILIARY_SCOPE156.json"),
    )
    print(json.dumps(assemble(parser.parse_args()), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
