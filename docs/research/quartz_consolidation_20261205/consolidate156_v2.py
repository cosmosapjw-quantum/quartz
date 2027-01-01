#!/usr/bin/env python3
"""Explicit curated archive, independent verification/restore, and sealed cleanup.
No discovery-based deletion. CLI never pushes, installs, or renames an output.
"""

from pathlib import Path, PurePosixPath
import argparse, copy, gzip, hashlib, io, json, os, re, stat, subprocess, sys, tarfile, time, traceback

MANIFEST = "MANIFEST156.json"
BASE = Path("/home/cosmosapjw/quantum/research")
PRIMARY = Path("/home/cosmosapjw/Dropbox/personal_projects/quartz")
CURRENT = BASE / "quartz_origin156_amortized_memory_20261205"
CLOSED_ROOTS = [
    CURRENT,
    BASE / "quartz_origin156_amortized_memory_run_20261205",
    BASE / "quartz_origin156_backup_hot_20261205",
    BASE / "quartz_origin156_backup_hot_20261205_operations",
    Path("/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups"),
]
PERMANENT = [
    PRIMARY / ".git",
    BASE / "quartz_p2_env_20261201",
    Path("/home/cosmosapjw/.local/share/uv/python"),
    BASE / "quartz_origin156_operations_20261205",
    BASE / "quartz_current_data_20261205",
]
AUXILIARY_RETIREMENT = [
    Path(x)
    for x in (
        "/home/cosmosapjw/Dropbox/FRG_Quartz_MCTS_and_Metacontrol.pdf",
        "/home/cosmosapjw/Dropbox/QUARTZ_FRG_THEORY_HANDOFF_20261130.zip",
        "/home/cosmosapjw/storage_cleanup_20261205_workstation/disk_cleanup_quartz_targets_audit_20261205.json",
        "/tmp/disk_cleanup_quartz_targets_audit_20261205.json",
        "/home/cosmosapjw/storage_cleanup_20261202_round7_worktree_metadata/quartz_multigame_decomp_20261130",
    )
]
CHUNK = 1024 * 1024


class Refusal(RuntimeError):
    pass


def need(ok, message):
    if not ok:
        raise Refusal(message)


def encoded(x):
    return (
        json.dumps(
            x,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def sha_bytes(x):
    return hashlib.sha256(x).hexdigest()


def pin(x):
    need(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x), "invalid SHA256 pin")
    return x


def strict_json(data):
    def pairs(items):
        d = {}
        for k, v in items:
            need(k not in d, "duplicate JSON key")
            d[k] = v
        return d

    def bad(x):
        raise Refusal("nonfinite JSON")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=bad)


def relative(x):
    need(
        isinstance(x, str) and x and "\\" not in x and "\x00" not in x,
        "invalid archive path",
    )
    p = PurePosixPath(x)
    need(
        not p.is_absolute()
        and str(p) == x
        and all(q not in (".", "..", "") for q in p.parts),
        "noncanonical archive path",
    )
    return x


def absolute(x, leaf_link=False):
    p = Path(x)
    need(
        p.is_absolute() and str(p) == os.path.normpath(str(p)) and "\n" not in str(p),
        "absolute canonical path required",
    )
    need(p.parent.resolve(strict=True) == p.parent, "symlink parent refused: " + str(p))
    if not leaf_link:
        need(not p.is_symlink(), "symlink leaf refused: " + str(p))
    return p


def stamp(s):
    return {
        "dev": s.st_dev,
        "ino": s.st_ino,
        "bytes": s.st_size,
        "mode": stat.S_IMODE(s.st_mode),
        "file_type": stat.S_IFMT(s.st_mode),
        "mtime_ns": s.st_mtime_ns,
        "ctime_ns": s.st_ctime_ns,
        "nlink": s.st_nlink,
        "allocated_bytes": s.st_blocks * 512,
    }


def fixed(s):
    return {k: s[k] for k in ("dev", "ino", "bytes", "mode", "file_type", "mtime_ns")}


def expected(s, x):
    if not x:
        return
    for k in ("dev", "ino", "bytes", "mode", "file_type", "mtime_ns"):
        if k in x:
            v = x[k]
            if k == "mode":
                v = stat.S_IMODE(v)
            need(s[k] == v, "expected source/root identity differs: " + k)


def fsync_dir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stable(path, contents=False):
    p = absolute(path)
    before = stamp(p.lstat())
    need(before["file_type"] == stat.S_IFREG, "regular file required: " + str(p))
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    h = hashlib.sha256()
    payload = []
    with os.fdopen(fd, "rb") as f:
        need(stamp(os.fstat(f.fileno())) == before, "file changed before open")
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            if contents:
                payload.append(b)
        need(stamp(os.fstat(f.fileno())) == before, "file changed during read")
    need(stamp(p.lstat()) == before, "file path changed during read")
    return {
        "path": str(p),
        "sha256": h.hexdigest(),
        "bytes": before["bytes"],
        "mode": before["mode"],
        "stat": before,
    }, b"".join(payload)


def load(path, expected_sha):
    ident, payload = stable(path, True)
    need(ident["sha256"] == pin(expected_sha), "input SHA256 differs: " + str(path))
    return strict_json(payload), ident


def new_json(path, value):
    p = absolute(path)
    payload = encoded(value)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    fsync_dir(p.parent)
    ident, _ = stable(p)
    need(ident["sha256"] == sha_bytes(payload), "JSON readback differs")
    return ident


def disjoint(a, b):
    return a != b and a not in b.parents and b not in a.parents


def git(repo, *args, stdout=subprocess.PIPE):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    r = subprocess.run(
        [
            "git",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.quotePath=false",
            "-c",
            "pack.threads=2",
            "-C",
            str(repo),
            *args,
        ],
        env=env,
        stdout=stdout,
        stderr=subprocess.PIPE,
    )
    need(
        r.returncode == 0,
        "git failed: "
        + " ".join(args[:3])
        + " "
        + r.stderr.decode(errors="replace")[-1500:],
    )
    return r.stdout.decode().strip() if isinstance(r.stdout, bytes) else ""


def git_state(repo):
    refs = {}
    for l in git(
        repo, "for-each-ref", "--format=%(refname)%00%(objectname)"
    ).splitlines():
        name, oid = l.split("\0")
        refs[name] = oid
    trees = []
    for block in git(repo, "worktree", "list", "--porcelain").split("\n\n"):
        d = {}
        for l in block.splitlines():
            k, _, v = l.partition(" ")
            d[k] = v
        if d:
            trees.append(d)
    return {
        "common_git_dir": git(
            repo, "rev-parse", "--path-format=absolute", "--git-common-dir"
        ),
        "head": git(repo, "rev-parse", "HEAD"),
        "refs": refs,
        "worktrees": trees,
        "object_format": git(repo, "rev-parse", "--show-object-format"),
    }


def make_bundle(repo, bundle, receipt):
    repo = absolute(repo)
    dest = absolute(bundle)
    out = absolute(receipt)
    before = git_state(repo)
    need(before["object_format"] == "sha1", "only observed SHA1 Git format supported")
    tips = sorted({x["HEAD"] for x in before["worktrees"] if "HEAD" in x})
    need(all(re.fullmatch("[0-9a-f]{40}", x) for x in tips), "worktree tip malformed")
    new_json(
        str(out) + ".started.json",
        {"schema": "origin156_bundle_started/v1", "state": before, "pid": os.getpid()},
    )
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            git(repo, "bundle", "create", "-", "--all", *tips, stdout=f)
            f.flush()
            os.fsync(f.fileno())
        fsync_dir(dest.parent)
        need(git_state(repo) == before, "Git refs/worktree tips changed during bundle")
        ident, _ = stable(dest)
        advertised = {}
        for line in git(repo, "bundle", "list-heads", str(dest)).splitlines():
            oid, name = line.split(" ", 1)
            advertised[name] = oid
        need(
            all(advertised.get(k) == v for k, v in before["refs"].items()),
            "bundle does not advertise all source refs",
        )
        value = {
            "schema": "origin156_git_bundle/v1",
            "status": "bundle_created_pending_independent_restore",
            "bundle": ident,
            "source": before,
            "included_worktree_tips": tips,
            "advertised_refs": advertised,
            "pid": os.getpid(),
            "completed_unix_ns": time.time_ns(),
            "detached_tips_named_in_mapping": True,
        }
        return new_json(out, value)
    except BaseException as e:
        new_json(
            str(out) + ".failure.json",
            {
                "schema": "origin156_bundle_failure/v1",
                "error": repr(e),
                "partial_bundle_preserved": os.path.lexists(dest),
                "pid": os.getpid(),
            },
        )
        raise


class HashReader:
    def __init__(self, f):
        self.f = f
        self.h = hashlib.sha256()
        self.count = 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        self.count += len(b)
        return b


def validate_rows(plan):
    need(plan.get("schema") == "origin156_archive_plan/v1", "archive plan schema")
    rows = plan["files"]
    need(isinstance(rows, list) and rows, "nonempty explicit files required")
    names = set()
    allowed = [absolute(p) for p in plan.get("source_roots", [])]
    for r in rows:
        p = absolute(r["source"])
        name = relative(r["archive_path"])
        need(
            name != MANIFEST
            and name not in names
            and not (
                name == "_verification_git156"
                or name.startswith("_verification_git156/")
            ),
            "reserved/duplicate archive member",
        )
        need(isinstance(r.get("role"), str) and r["role"], "explicit role required")
        need(
            not allowed or any(p == a or a in p.parents for a in allowed),
            "source outside declared roots",
        )
        names.add(name)
    for name in names:
        need(
            not any(
                str(p) in names for p in PurePosixPath(name).parents if str(p) != "."
            ),
            "file/member prefix collision",
        )
    return rows


def archive(plan_path, plan_sha, dest, receipt):
    plan, pident = load(plan_path, plan_sha)
    rows = validate_rows(plan)
    dest = absolute(dest)
    receipt = absolute(receipt)
    need(not os.path.lexists(dest), "archive already exists; no overwrite/retry")
    start = {
        "schema": "origin156_archive_started/v1",
        "plan": pident,
        "archive": str(dest),
        "pid": os.getpid(),
        "started_unix_ns": time.time_ns(),
    }
    new_json(str(receipt) + ".started.json", start)
    members = []
    seen_sources = {}
    try:
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=1
            ) as gz:
                with tarfile.open(
                    fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT
                ) as tar:
                    for row in rows:
                        p = absolute(row["source"])
                        before = stamp(p.lstat())
                        expected(before, row.get("expected_stat"))
                        need(
                            before["file_type"] == stat.S_IFREG
                            and not (before["mode"] & 0o6000),
                            "regular non-setid source required",
                        )
                        ti = tarfile.TarInfo(relative(row["archive_path"]))
                        ti.size = before["bytes"]
                        ti.mode = before["mode"]
                        ti.uid = ti.gid = 0
                        ti.uname = ti.gname = ""
                        ti.mtime = before["mtime_ns"] // 1000000000
                        ti.pax_headers = {
                            "mtime": str(ti.mtime)
                            + "."
                            + str(before["mtime_ns"] % 1000000000).zfill(9)
                        }
                        filefd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
                        with os.fdopen(filefd, "rb") as f:
                            need(
                                stamp(os.fstat(f.fileno())) == before,
                                "source changed before tar read",
                            )
                            reader = HashReader(f)
                            tar.addfile(ti, reader)
                            need(f.read(1) == b"", "source grew during tar read")
                            need(
                                stamp(os.fstat(f.fileno())) == before,
                                "source changed during tar read",
                            )
                        need(
                            stamp(p.lstat()) == before,
                            "source path changed during tar read",
                        )
                        digest = reader.h.hexdigest()
                        need(reader.count == before["bytes"], "short source read")
                        if row.get("sha256"):
                            need(
                                digest == pin(row["sha256"]),
                                "selected source SHA differs",
                            )
                        item = {
                            "archive_path": row["archive_path"],
                            "source": str(p),
                            "role": row["role"],
                            "sha256": digest,
                            "bytes": reader.count,
                            "mode": before["mode"],
                            "source_stat": before,
                        }
                        members.append(item)
                        seen_sources[str(p)] = before
                        if len(members) % 100 == 0:
                            print(
                                json.dumps(
                                    {"phase": "archive", "members": len(members)}
                                ),
                                flush=True,
                            )
                    for p, s in seen_sources.items():
                        need(
                            stamp(absolute(p).lstat()) == s,
                            "retained source changed before archive seal",
                        )
                    manifest = {
                        "schema": "origin156_curated_archive_manifest/v1",
                        "plan_sha256": pident["sha256"],
                        "members": members,
                        "policy": plan.get("policy", {}),
                        "source_identity_before_after": True,
                        "source_sha256_for_every_retained_member": True,
                        "symlinks_followed": False,
                    }
                    payload = encoded(manifest)
                    ti = tarfile.TarInfo(MANIFEST)
                    ti.size = len(payload)
                    ti.mode = 0o600
                    ti.mtime = 0
                    tar.addfile(ti, io.BytesIO(payload))
            raw.flush()
            os.fsync(raw.fileno())
        fsync_dir(dest.parent)
        ident, _ = stable(dest)
        for p, s in seen_sources.items():
            need(
                stamp(absolute(p).lstat()) == s,
                "retained source changed after archive hash",
            )
        result = {
            "schema": "origin156_curated_archive/v1",
            "status": "archive_created_pending_independent_verification",
            "archive": ident,
            "plan": pident,
            "manifest_sha256": sha_bytes(payload),
            "members": len(members),
            "retained_bytes": sum(m["bytes"] for m in members),
            "pid": os.getpid(),
            "finished_unix_ns": time.time_ns(),
            "source_stat_recheck": True,
            "file_and_parent_fsync": True,
        }
        return new_json(receipt, result)
    except BaseException as e:
        new_json(
            str(receipt) + ".failure.json",
            {
                "schema": "origin156_archive_failure/v1",
                "error": repr(e),
                "partial_archive_preserved": os.path.lexists(dest),
                "completed_members": len(members),
                "pid": os.getpid(),
            },
        )
        raise


def restore_bundle(bundle_path, record, restore_root, index):
    need(record.get("schema") == "origin156_git_bundle/v1", "bundle receipt schema")
    ident, _ = stable(bundle_path)
    need(ident["sha256"] == record["bundle"]["sha256"], "restored bundle SHA mismatch")
    bare = restore_root / "_verification_git156" / str(index)
    bare.mkdir(parents=True, exist_ok=False)
    git(bare, "init", "--bare", "--quiet")
    git(bare, "bundle", "verify", str(bundle_path))
    git(bare, "fetch", "--quiet", "--no-tags", str(bundle_path), "+refs/*:refs/*")
    actual = {}
    for line in git(
        bare, "for-each-ref", "--format=%(refname)%00%(objectname)"
    ).splitlines():
        name, oid = line.split("\0")
        actual[name] = oid
    need(
        all(actual.get(k) == v for k, v in record["source"]["refs"].items()),
        "restored Git refs differ",
    )
    objects = sorted(
        set(record["source"]["refs"].values()) | set(record["included_worktree_tips"])
    )
    for oid in objects:
        git(bare, "cat-file", "-e", oid)
    return {
        "source_common_git_dir": record["source"]["common_git_dir"],
        "bundle_sha256": ident["sha256"],
        "restored_bare_repository": str(bare),
        "source_refs_verified": len(record["source"]["refs"]),
        "required_object_ids_verified": objects,
        "all_worktree_tips_verified": True,
        "no_prerequisite_bundle": True,
    }


def verify_archive(archive_path, receipt_path, receipt_sha, output, restore_dir):
    rec, rid = load(receipt_path, receipt_sha)
    need(
        rec.get("schema") == "origin156_curated_archive/v1"
        and rec["status"] == "archive_created_pending_independent_verification",
        "archive receipt schema/status",
    )
    need(rec["pid"] != os.getpid(), "independent verifier process required")
    archive_path = absolute(archive_path)
    restore = absolute(restore_dir)
    output = absolute(output)
    need(
        disjoint(restore, archive_path) and disjoint(restore, output),
        "restore/output overlap",
    )
    need(not os.path.lexists(restore), "fresh restore directory required")
    before, _ = stable(archive_path)
    need(
        before["sha256"] == rec["archive"]["sha256"]
        and before["bytes"] == rec["archive"]["bytes"],
        "archive full SHA/size differs",
    )
    restore.mkdir(mode=0o700)
    fsync_dir(restore.parent)
    observed = {}
    manifest = None
    manifest_payload = None
    started = time.time_ns()
    try:
        from decimal import Decimal

        with tarfile.open(archive_path, "r|gz") as tar:
            for ti in tar:
                name = relative(ti.name)
                need(
                    ti.isreg() and name not in observed and manifest is None,
                    "nonregular/duplicate/postmanifest member",
                )
                need(
                    not (
                        name == "_verification_git156"
                        or name.startswith("_verification_git156/")
                    ),
                    "reserved restore namespace",
                )
                stream = tar.extractfile(ti)
                need(stream is not None, "missing member payload")
                if name == MANIFEST:
                    need(
                        ti.size <= 256 * 1024 * 1024 and ti.mode == 0o600,
                        "manifest size/mode",
                    )
                    manifest_payload = stream.read()
                    need(len(manifest_payload) == ti.size, "short manifest")
                    need(
                        sha_bytes(manifest_payload) == rec["manifest_sha256"],
                        "manifest SHA differs",
                    )
                    manifest = strict_json(manifest_payload)
                    continue
                need(not (ti.mode & 0o6000), "set-id member refused")
                target = restore / name
                target.parent.mkdir(parents=True, exist_ok=True)
                need(
                    target.parent.resolve(strict=True) == target.parent
                    and restore in target.parents,
                    "restore path escaped",
                )
                fd = os.open(
                    target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                )
                h = hashlib.sha256()
                size = 0
                ns = int(
                    Decimal(ti.pax_headers.get("mtime", str(ti.mtime))) * 1000000000
                )
                with os.fdopen(fd, "wb") as f:
                    while True:
                        b = stream.read(CHUNK)
                        if not b:
                            break
                        f.write(b)
                        h.update(b)
                        size += len(b)
                    f.flush()
                    os.fchmod(f.fileno(), ti.mode)
                    os.utime(target, ns=(ns, ns), follow_symlinks=False)
                    os.fsync(f.fileno())
                need(size == ti.size, "short tar payload")
                restored, _ = stable(target)
                need(
                    restored["sha256"] == h.hexdigest()
                    and restored["bytes"] == size
                    and restored["mode"] == ti.mode,
                    "restore byte/mode readback differs",
                )
                observed[name] = {
                    "sha256": h.hexdigest(),
                    "bytes": size,
                    "mode": ti.mode,
                    "mtime_ns": ns,
                }
        need(
            manifest is not None
            and manifest.get("schema") == "origin156_curated_archive_manifest/v1",
            "missing archive manifest",
        )
        need(
            manifest["plan_sha256"] == rec["plan"]["sha256"],
            "archive plan identity differs",
        )
        listed = {}
        for item in manifest["members"]:
            name = relative(item["archive_path"])
            need(name not in listed, "duplicate manifest row")
            listed[name] = item
            need(name in observed, "manifest payload missing")
            need(
                all(observed[name][k] == item[k] for k in ("sha256", "bytes", "mode")),
                "manifest payload SHA/mode/size differs",
            )
            need(
                observed[name]["mtime_ns"] == item["source_stat"]["mtime_ns"],
                "manifest mtime differs",
            )
        need(
            set(listed) == set(observed) and len(listed) == rec["members"],
            "unexpected or missing archive member",
        )
        need(
            stamp(archive_path.lstat()) == before["stat"],
            "archive changed during restore",
        )
        bundles = [m for m in manifest["members"] if m["role"] == "git_bundle"]
        bundle_proofs = []
        br = [m for m in manifest["members"] if m["role"] == "git_bundle_receipt"]
        for i, b in enumerate(bundles):
            matching = []
            for row in br:
                value = strict_json((restore / row["archive_path"]).read_bytes())
                if value.get("bundle", {}).get("sha256") == b["sha256"]:
                    matching.append(value)
            need(
                len(matching) == 1, "each Git bundle needs one matching bundled receipt"
            )
            bundle_proofs.append(
                restore_bundle(restore / b["archive_path"], matching[0], restore, i)
            )
        for folder, dirs, files in os.walk(restore, topdown=False, followlinks=False):
            fsync_dir(Path(folder))
        fsync_dir(restore.parent)
        result = {
            "schema": "origin156_curated_archive_verification/v1",
            "status": "full_archive_and_restore_verified",
            "archive": before,
            "archive_receipt": rid,
            "manifest_sha256": rec["manifest_sha256"],
            "manifest": manifest,
            "verified_members": len(listed),
            "restored_files": len(observed),
            "restore_root": str(restore),
            "git_bundle_proofs": bundle_proofs,
            "pid": os.getpid(),
            "started_unix_ns": started,
            "finished_unix_ns": time.time_ns(),
            "full_compressed_SHA_verified": True,
            "all_member_SHA_mode_verified": True,
        }
        return new_json(output, result)
    except BaseException as e:
        new_json(
            str(output) + ".failure.json",
            {
                "schema": "origin156_archive_verification_failure/v1",
                "error": repr(e),
                "restored_files_before_failure": len(observed),
                "restore_root_preserved": str(restore),
                "archive_preserved": True,
                "pid": os.getpid(),
            },
        )
        raise


def snapshot_tree(path):
    p = absolute(path, leaf_link=True)
    root = stamp(p.lstat())
    items = []
    stack = [(p, "")]
    while stack:
        q, rel = stack.pop()
        s = stamp(q.lstat())
        row = {"relative": rel, "stat": s}
        need(s["dev"] == root["dev"], "nested mount refused")
        if s["file_type"] == stat.S_IFLNK:
            row["link_target"] = os.readlink(q)
        elif s["file_type"] == stat.S_IFDIR:
            with os.scandir(q) as entries:
                for e in entries:
                    child = e.name if not rel else rel + "/" + e.name
                    stack.append((Path(e.path), child))
        else:
            need(s["file_type"] == stat.S_IFREG, "special file in cleanup tree refused")
        items.append(row)
    return sorted(items, key=lambda x: x["relative"])


def tree_key(items):
    return [
        {
            "relative": x["relative"],
            "identity": fixed(x["stat"]),
            **({"link_target": x["link_target"]} if "link_target" in x else {}),
        }
        for x in items
    ]


def safe_targets(paths, extra=(), allow_closed=False):
    roots = [absolute(x["path"], leaf_link=True) for x in paths]
    for p in roots:
        need(
            str(p) not in ("/", "/home", "/mnt", "/tmp", "/usr", "/etc", "/var"),
            "broad/system deletion refused",
        )
        need(
            p != PRIMARY and p not in PRIMARY.parents,
            "primary repository or ancestor protected",
        )
        if p.parent in {x.parent for x in AUXILIARY_RETIREMENT}:
            need(
                p in AUXILIARY_RETIREMENT,
                "only exact auxiliary retirement roots are permitted in this parent",
            )
        if PRIMARY in p.parents:
            generated = any(
                p == PRIMARY / n or PRIMARY / n in p.parents
                for n in ("results", "artifacts", "tmp", "target")
            )
            cache = (
                p.name in ("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache")
                and ".git" not in p.relative_to(PRIMARY).parts
            )
            private_context = p == PRIMARY / "QUARTZ_CLAUE_SCIENTIST_AGENT_CONTEXT.md"
            need(generated or cache or private_context, "primary source is protected")
        if p.parent == PRIMARY.parent:
            need(p.name.startswith("quartz_"), "unrelated Dropbox sibling refused")
        for protected in PERMANENT + [Path(x) for x in extra]:
            need(disjoint(p, protected), "protected cleanup overlap: " + str(protected))
        if not allow_closed:
            for protected in CLOSED_ROOTS:
                need(disjoint(p, protected), "original156 closure still protected")
    for i, p in enumerate(roots):
        for q in roots[:i]:
            need(disjoint(p, q), "nested/duplicate cleanup targets")
    if CURRENT in roots:
        need(roots[-1] == CURRENT, "current156 worktree must be last")
    return roots


def plan_cleanup(request, request_sha, output):
    req, rid = load(request, request_sha)
    need(req.get("schema") == "origin156_cleanup_request/v1", "cleanup request schema")
    paths = req["paths"]
    need(isinstance(paths, list) and paths, "explicit cleanup paths required")
    roots = safe_targets(
        paths,
        req.get("protected_roots", []),
        req.get("allow_closed156_retirement", False),
    )
    sealed = []
    for row, p in zip(paths, roots):
        need(
            row.get("kind") in ("worktree", "directory", "file", "symlink")
            and isinstance(row.get("reason"), str)
            and row["reason"],
            "kind/reason required",
        )
        items = snapshot_tree(p)
        expected(items[0]["stat"], row.get("identity"))
        if row["kind"] in ("worktree", "directory"):
            need(
                items[0]["stat"]["file_type"] == stat.S_IFDIR,
                "directory target required",
            )
        elif row["kind"] == "symlink":
            need(
                items[0]["stat"]["file_type"] == stat.S_IFLNK,
                "literal symlink target required",
            )
        else:
            need(
                items[0]["stat"]["file_type"] == stat.S_IFREG,
                "regular file target required",
            )
        item = {
            **row,
            "path": str(p),
            "parent_identity": stamp(p.parent.lstat()),
            "entries": items,
            "tree_metadata_sha256": sha_bytes(encoded(tree_key(items))),
        }
        if row["kind"] == "worktree":
            g = git_state(p)
            need(
                str(p) in {x["worktree"] for x in g["worktrees"]},
                "not a registered worktree",
            )
            need(
                g["common_git_dir"] != str(p / ".git"),
                "primary/standalone repository cannot be retired as a worktree",
            )
            item["git"] = {"common_git_dir": g["common_git_dir"], "head": g["head"]}
        sealed.append(item)
        print(
            json.dumps(
                {"phase": "cleanup_plan", "paths": len(sealed), "entries": len(items)}
            ),
            flush=True,
        )
    value = {
        "schema": "origin156_sealed_cleanup_plan/v1",
        "request": rid,
        "paths": sealed,
        "protected_roots": req.get("protected_roots", []),
        "allow_closed156_retirement": req.get("allow_closed156_retirement", False),
        "retired_raw_content_hash_required": False,
        "identity_fields": list(fixed(stamp(Path(__file__).stat()))),
        "pid": os.getpid(),
        "created_unix_ns": time.time_ns(),
    }
    return new_json(output, value)


def live_bindings(roots):
    found = []

    def matches(s):
        return any(s == str(p) or s.startswith(str(p) + "/") for p in roots)

    for e in os.scandir("/proc"):
        if not e.name.isdecimal() or int(e.name) == os.getpid():
            continue
        p = Path(e.path)
        bound = []
        try:
            for n in ("cwd", "exe"):
                try:
                    q = os.readlink(p / n)
                    if matches(q):
                        bound.append({"kind": n, "path": q})
                except OSError:
                    pass
            try:
                for arg in (p / "cmdline").read_bytes().split(b"\0"):
                    s = arg.decode(errors="replace")
                    if s.startswith("/") and "\n" not in s and matches(s):
                        bound.append({"kind": "argument_path", "path": s})
            except OSError:
                pass
            try:
                for fd in os.scandir(p / "fd"):
                    try:
                        q = os.readlink(fd.path)
                        if matches(q):
                            bound.append({"kind": "fd", "path": q})
                    except OSError:
                        pass
            except OSError:
                pass
            try:
                for line in (p / "maps").read_text().splitlines():
                    parts = line.split(None, 5)
                    if len(parts) == 6 and matches(parts[5]):
                        bound.append({"kind": "mapped_file", "path": parts[5]})
            except OSError:
                pass
            if bound:
                found.append(
                    {
                        "pid": int(e.name),
                        "name": (p / "comm").read_text().strip(),
                        "bindings": bound,
                    }
                )
        except OSError:
            pass
    return found


def validate_original_closure(original):
    old = (
        original.get("schema") == "origin156_final_operational_closure/v1"
        and original.get("status")
        == "twenty_stages_published_external_restore_verified_duplicates_removed"
    )
    ssd = (
        original.get("schema") == "origin156_ssd_operational_closure/v1"
        and original.get("status")
        == "twenty_stages_published_ssd_restore_verified_usb_copy_incomplete"
    )
    need(old or ssd, "original156 operational closure is incomplete")
    if ssd:
        media = original.get("backup_media", {})
        need(
            media.get("checkpoint_path")
            == str(BASE / "quartz_origin156_backup_hot_20261205")
            and media.get("independent_physical_device") is False
            and media.get("usb_completion") is False,
            "SSD media contract differs",
        )
        need(
            original.get("pinned_full_restore_verified") is True
            and original.get("source_pins", {}).get("restore156.py", {}).get("sha256")
            == "afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0",
            "original pinned SSD restore missing",
        )
        need(
            original.get("recovery_evidence", {})
            .get("STOP_V3_VERIFIED156.json", {})
            .get("sha256")
            == "3b75746c111b71177812d982512d9cc532c07e6131fa8e3143610790298525e7",
            "exact stopped USB writer evidence missing",
        )
        need(
            original.get("immutable_legacy_STATE", {}).get("sha256")
            == "eeed6b94e2a2cb14dbfa416be62eec08b0c737173603b931a705e66630a36df2"
            and original.get("storage_policy", {})
            .get("declaration", {})
            .get("protocol")
            == "origin156_explicit_same_device_ssd_checkpoint/v1",
            "explicit SSD/legacy STATE protocol missing",
        )
        restored = original.get("restored", {})
        need(
            restored.get("paths", 0) > 0
            and restored.get("paths")
            == restored.get("file_modes_and_sizes_verified")
            == restored.get("post_probe_paths_verified"),
            "SSD full path/mode/post-probe coverage missing",
        )
        need(
            original.get("actual_candidates") == 20
            and original.get("actual_empirical_events") == 9
            and len(original.get("final_weights", {})) == 20,
            "SSD scientific closure census differs",
        )
    need(
        original.get("publication_stages")
        == original.get("drift_watchdog_stages")
        == 20,
        "original20 stage/drift coverage",
    )
    need(
        original.get("stage_order")
        == [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)],
        "original stage order differs",
    )
    need(
        all(
            original.get(k) is True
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
            original.get("restored", {}).get(k) == "implementation_verified"
            for k in ("native_status", "external_status")
        ),
        "original restore probes incomplete",
    )
    return (
        "promoted_SSD_same_device_USB_incomplete"
        if ssd
        else "original_external_restore_and_duplicate_cleanup"
    )


def validate_gates(path, sha, verification, roots):
    gates, ident = load(path, sha)
    need(gates.get("schema") == "origin156_cleanup_gates/v1", "cleanup gates schema")
    proofs = {}
    for name in ("original_closure", "portable_runtime"):
        entry = gates[name]
        value, identity = load(entry["path"], entry["sha256"])
        need(
            isinstance(entry.get("require"), dict) and entry["require"],
            "explicit gate field expectations required",
        )
        for key, want in entry["require"].items():
            need(value.get(key) == want, "gate field mismatch: " + name + "/" + key)
        need(
            all(disjoint(Path(entry["path"]), r) for r in roots),
            "gate receipt must survive cleanup",
        )
        proofs[name] = {"identity": identity, "value": value}
    original = proofs["original_closure"]["value"]
    proofs["original_storage_contract"] = validate_original_closure(original)
    p = proofs["portable_runtime"]["value"]
    need(
        p.get("schema") == "origin156_consolidated_runtime_invocation/v1"
        and p.get("status") == "implementation_verified",
        "portable runtime unsuccessful",
    )
    need(
        p.get("completed_probes") == 46 and len(p.get("receipts", [])) == 46,
        "portable46 coverage",
    )
    need(
        p.get("new_scientific_fits") == p.get("new_scientific_games") == 0
        and p.get("allocation_credit") is False,
        "portable probe claim scope",
    )
    need(
        p.get("source_and_input_stat_recheck") is True
        and p.get("full_RUN_restore_claimed") is False,
        "portable input check absent",
    )
    need(
        p.get("started_unix_ns", 0) >= verification["finished_unix_ns"],
        "fresh runtime probe must follow independent archive verification",
    )
    for key in ("repo", "data", "output"):
        root = absolute(p[key])
        need(
            all(root != r and r not in root.parents for r in roots),
            "portable runtime depends on retired " + key,
        )
    retained, retained_id = load(
        p["retention_manifest"]["path"], p["retention_manifest"]["sha256"]
    )
    need(
        all(disjoint(Path(p["retention_manifest"]["path"]), r) for r in roots),
        "retention evidence must survive cleanup",
    )
    need(
        retained.get("schema") == "origin156_consolidated_M_runtime_retention/v1"
        and retained.get("files"),
        "invalid/empty runtime retention closure",
    )
    need(
        retained.get("runner_sha256") == p.get("runner_sha256")
        and retained.get("repository", {}).get("head") == p.get("repo_head"),
        "runtime source/head binding differs",
    )
    archived = {
        (m["sha256"], m["bytes"], m["mode"]): m["archive_path"]
        for m in verification["manifest"]["members"]
    }
    covered = []
    for member in retained["files"]:
        need(member.get("scope") in ("repo", "data"), "unknown runtime retention scope")
        needed = absolute(Path(p[member["scope"]]) / relative(member["path"]))
        need(
            all(needed != r and r not in needed.parents for r in roots),
            "retired path contains a required runtime file",
        )
        current, _ = stable(needed)
        key = member["sha256"], member["bytes"], member["mode"]
        need(
            (current["sha256"], current["bytes"], current["mode"]) == key,
            "runtime input changed after probe",
        )
        if key in archived:
            covered.append(
                {
                    "scope": member["scope"],
                    "path": member["path"],
                    "archive_member": archived[key],
                }
            )
            continue
        need(member["scope"] == "repo", "runtime data missing from verified archive")
        proof = next(
            (
                b
                for b in verification["git_bundle_proofs"]
                if p["repo_head"] in b["required_object_ids_verified"]
            ),
            None,
        )
        need(proof is not None, "runtime repository HEAD missing from restored bundle")
        bare = Path(proof["restored_bare_repository"])
        line = git(bare, "ls-tree", p["repo_head"], "--", member["path"])
        need("\t" in line, "runtime repository file missing from bundled tree")
        metadata, name = line.split("\t", 1)
        mode, kind, oid = metadata.split()
        need(
            name == member["path"] and kind == "blob",
            "bundled runtime path/type mismatch",
        )
        # Git regular-file modes encode the owner-execute bit, not all POSIX permissions.
        # Current full filesystem mode was checked against retention above; archive
        # coverage retains its exact mode key. Only this Git-blob fallback is semantic.
        need(mode in ("100644", "100755"), "bundled runtime Git mode is not regular")
        need(
            type(member["mode"]) is int and 0 <= member["mode"] <= 0o777,
            "invalid runtime permission mode",
        )
        need(
            bool(member["mode"] & stat.S_IXUSR) == (mode == "100755"),
            "bundled runtime executable bit mismatch",
        )
        content = subprocess.run(
            ["git", "-C", str(bare), "cat-file", "blob", oid],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        ).stdout
        need(
            (sha_bytes(content), len(content)) == key[:2],
            "bundled runtime bytes differ",
        )
        covered.append(
            {
                "scope": "repo",
                "path": member["path"],
                "bundle_sha256": proof["bundle_sha256"],
                "blob": oid,
                "git_mode": mode,
                "filesystem_mode": member["mode"],
                "mode_comparison": "Git owner-execute bit; full filesystem mode checked against retention",
            }
        )
    proofs["runtime_archive_coverage"] = {
        "files": len(covered),
        "mapping_sha256": sha_bytes(encoded(covered)),
        "git_fallback_files": sum("git_mode" in row for row in covered),
        "git_mode_semantics": "regular 100644/100755 matched to filesystem owner-execute bit (S_IXUSR)",
        "current_filesystem_mode_exact_retention_check": True,
        "archive_member_mode_exact_check": True,
    }
    seen = set()
    for receipt in p["receipts"]:
        q, qi = load(receipt["path"], receipt["sha256"])
        need(
            q.get("status") == "implementation_verified"
            and q.get("answered_native_searches") == 1
            and q.get("pending_native_search") is False,
            "failed/pending native probe",
        )
        pair = q.get("lane"), q.get("seed")
        need(
            pair not in seen and q.get("arm") == "cpu_fresh156",
            "duplicate/wrong-arm native probe",
        )
        seen.add(pair)
        need(
            q.get("native_process", {}).get("exit_code") == 0,
            "native probe exit failure",
        )
        need(
            all(disjoint(Path(receipt["path"]), r) for r in roots),
            "probe evidence must survive cleanup",
        )
    return ident, proofs


class Journal:
    def __init__(self, path):
        self.path = absolute(path)
        fd = os.open(
            self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
        )
        self.f = os.fdopen(fd, "wb")
        fsync_dir(self.path.parent)

    def emit(self, kind, **value):
        self.f.write(encoded({"kind": kind, "time_ns": time.time_ns(), **value}))
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


def unlink_planned(row, progress):
    root = Path(row["path"])
    expected_tree = row["entries"]
    byrel = {x["relative"]: x for x in expected_tree}
    # Each leaf is addressed through an opened, identity-checked parent directory.
    for item in sorted(
        expected_tree,
        key=lambda x: (x["relative"].count("/"), bool(x["relative"])),
        reverse=True,
    ):
        rel = item["relative"]
        p = root / rel if rel else root
        parent = p.parent
        absolute(parent)
        parent_before = stamp(parent.lstat())
        parent_rel = str(PurePosixPath(rel).parent) if rel else None
        planned_parent = (
            row["parent_identity"]
            if not rel
            else byrel["" if parent_rel == "." else parent_rel]["stat"]
        )
        need(
            all(
                parent_before[k] == planned_parent[k]
                for k in ("dev", "ino", "mode", "file_type")
            ),
            "planned parent identity changed",
        )
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            need(
                (os.fstat(fd).st_dev, os.fstat(fd).st_ino)
                == (parent_before["dev"], parent_before["ino"]),
                "parent changed before unlink",
            )
            now = stamp(os.stat(p.name, dir_fd=fd, follow_symlinks=False))
            old = item["stat"]
            if old["file_type"] == stat.S_IFDIR:
                need(
                    all(now[k] == old[k] for k in ("dev", "ino", "mode", "file_type")),
                    "planned directory identity changed",
                )
                os.rmdir(p.name, dir_fd=fd)
            else:
                need(fixed(now) == fixed(old), "planned leaf identity changed")
                if "link_target" in item:
                    need(
                        os.readlink(p.name, dir_fd=fd) == item["link_target"],
                        "planned symlink target changed",
                    )
                os.unlink(p.name, dir_fd=fd)
            progress["removed_entries"] += 1
            progress["last_removed_path"] = str(p)
            if not rel:
                progress["root_unlinked"] = True
        finally:
            os.close(fd)
    fsync_dir(root.parent)


def cleanup(
    plan_path,
    plan_sha,
    verification_path,
    verification_sha,
    gates_path,
    gates_sha,
    journal_path,
):
    plan, pid = load(plan_path, plan_sha)
    need(
        plan.get("schema") == "origin156_sealed_cleanup_plan/v1",
        "sealed cleanup schema",
    )
    ver, vid = load(verification_path, verification_sha)
    need(
        ver.get("schema") == "origin156_curated_archive_verification/v1"
        and ver.get("status") == "full_archive_and_restore_verified",
        "independent archive verification required",
    )
    need(
        ver.get("full_compressed_SHA_verified") is True
        and ver.get("all_member_SHA_mode_verified") is True,
        "archive verification incomplete",
    )
    held = [
        ver["archive"]["path"],
        str(verification_path),
        str(plan_path),
        str(gates_path),
        str(journal_path),
        str(Path(__file__).resolve()),
        ver["restore_root"],
    ]
    roots = safe_targets(
        plan["paths"],
        plan.get("protected_roots", []) + held,
        plan.get("allow_closed156_retirement", False),
    )
    need(
        all(Path.cwd() != r and r not in Path.cwd().parents for r in roots),
        "cleanup process cwd is inside a retired target",
    )
    gates, gproof = validate_gates(gates_path, gates_sha, ver, roots)
    current_archive, _ = stable(ver["archive"]["path"])
    need(
        current_archive["sha256"] == ver["archive"]["sha256"],
        "verified archive changed",
    )
    bindings = live_bindings(roots)
    need(
        not bindings, "live process references deletion target: " + json.dumps(bindings)
    )
    # Recheck every retained source at the moment before retirement; omitted raw is metadata-only.
    for member in ver["manifest"]["members"]:
        ident, _ = stable(member["source"])
        need(
            ident["sha256"] == member["sha256"]
            and ident["bytes"] == member["bytes"]
            and ident["mode"] == member["mode"],
            "retained source changed since archive",
        )
        expected(ident["stat"], member["source_stat"])
    for row in plan["paths"]:
        parent_now = stamp(Path(row["path"]).parent.lstat())
        need(
            all(
                parent_now[k] == row["parent_identity"][k]
                for k in ("dev", "ino", "mode", "file_type")
            ),
            "target parent identity changed since plan",
        )
        now = snapshot_tree(row["path"])
        need(
            sha_bytes(encoded(tree_key(now))) == row["tree_metadata_sha256"],
            "cleanup tree changed since plan: " + row["path"],
        )
        if row["kind"] == "worktree":
            g = git_state(row["path"])
            need(
                g["common_git_dir"] == row["git"]["common_git_dir"]
                and g["head"] == row["git"]["head"],
                "worktree Git identity changed",
            )
            proof = [
                b
                for b in ver["git_bundle_proofs"]
                if b["source_common_git_dir"] == g["common_git_dir"]
            ]
            need(
                proof
                and row["git"]["head"] in proof[0]["required_object_ids_verified"],
                "worktree tip absent from restored bundle proof",
            )
    journal = Journal(journal_path)
    results = []
    progress = {}
    try:
        journal.emit(
            "cleanup_started",
            plan=pid,
            verification=vid,
            gates=gates,
            pid=os.getpid(),
            bindings=bindings,
        )
        for row in plan["paths"]:
            p = Path(row["path"])
            progress = {"path": str(p), "removed_entries": 0, "root_unlinked": False}
            need(
                sha_bytes(encoded(tree_key(snapshot_tree(p))))
                == row["tree_metadata_sha256"],
                "target changed before deletion",
            )
            if p in CLOSED_ROOTS:
                need(not live_bindings([p]), "closed156 target became live again")
            journal.emit(
                "before_root",
                path=str(p),
                kind_of_target=row["kind"],
                reason=row["reason"],
                tree_metadata_sha256=row["tree_metadata_sha256"],
                planned_entries=len(row["entries"]),
            )
            unlink_planned(row, progress)
            if row["kind"] == "worktree":
                common = Path(row["git"]["common_git_dir"])
                git(common, "worktree", "remove", "--force", str(p))
                need(
                    str(p)
                    not in {x["worktree"] for x in git_state(common)["worktrees"]},
                    "worktree registry entry remains",
                )
            need(not os.path.lexists(p), "deleted root still exists")
            results.append(copy.deepcopy(progress))
            journal.emit("after_root", **progress)
            print(
                json.dumps(
                    {
                        "phase": "cleanup",
                        "completed_roots": len(results),
                        "path": str(p),
                    }
                ),
                flush=True,
            )
        result = {
            "schema": "origin156_curated_cleanup/v1",
            "status": "planned_cleanup_completed",
            "completed_roots": results,
            "plan_sha256": pid["sha256"],
            "archive_sha256": current_archive["sha256"],
            "verification_sha256": vid["sha256"],
            "gates_sha256": gates["sha256"],
            "finished_unix_ns": time.time_ns(),
        }
        journal.emit("cleanup_completed", **result)
        return result
    except BaseException as e:
        failure = {
            "error": repr(e),
            "completed_roots": results,
            "current": progress,
            "current_root_exists": os.path.lexists(progress["path"])
            if progress
            else None,
        }
        print(
            json.dumps({"phase": "cleanup_failed", **failure}),
            file=sys.stderr,
            flush=True,
        )
        try:
            journal.emit("cleanup_failed", **failure)
        except BaseException as log_error:
            print(
                json.dumps(
                    {
                        "phase": "cleanup_failure_journal_failed",
                        "error": repr(log_error),
                        **failure,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
        raise
    finally:
        journal.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    b = subs.add_parser("bundle")
    for x in ("repo", "bundle", "receipt"):
        b.add_argument("--" + x, required=True)
    a = subs.add_parser("archive")
    for x in ("plan", "plan-sha256", "archive", "receipt"):
        a.add_argument("--" + x, required=True)
    v = subs.add_parser("verify")
    for x in ("archive", "receipt", "receipt-sha256", "output", "restore-dir"):
        v.add_argument("--" + x, required=True)
    c = subs.add_parser("plan-cleanup")
    for x in ("request", "request-sha256", "output"):
        c.add_argument("--" + x, required=True)
    c = subs.add_parser("cleanup")
    for x in (
        "plan",
        "plan-sha256",
        "verification",
        "verification-sha256",
        "gates",
        "gates-sha256",
        "journal",
    ):
        c.add_argument("--" + x, required=True)
    x = p.parse_args()
    if x.command == "bundle":
        r = make_bundle(x.repo, x.bundle, x.receipt)
    elif x.command == "archive":
        r = archive(x.plan, x.plan_sha256, x.archive, x.receipt)
    elif x.command == "verify":
        r = verify_archive(
            x.archive, x.receipt, x.receipt_sha256, x.output, x.restore_dir
        )
    elif x.command == "plan-cleanup":
        r = plan_cleanup(x.request, x.request_sha256, x.output)
    else:
        r = cleanup(
            x.plan,
            x.plan_sha256,
            x.verification,
            x.verification_sha256,
            x.gates,
            x.gates_sha256,
            x.journal,
        )
    print(json.dumps({"command": x.command, "result": r}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
