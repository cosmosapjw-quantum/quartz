#!/usr/bin/env python3
"""Read back the latest published interim150 backup without changing research data.

Run only after the verifier itself and final settled receipts are committed,
backed up and pushed. This intentionally tests a delta bundle with an explicit
shallow BASE prerequisite fetched from OLD, not a standalone historical archive.
Every CAS object and every current source path is stream-hashed. Selected model
files are copied into a fresh readback directory; no source, weight, bundle or
previous readback directory is removed.
"""

from common import *
import argparse
import re
import struct
import traceback
import uuid
import zipfile
from pathlib import PurePosixPath

MODEL_SUFFIXES = {".bin", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(argv, cwd, timeout=120):
    result = subprocess.run(
        [str(x) for x in argv],
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            json.dumps(
                dict(
                    command=[str(x) for x in argv],
                    cwd=str(cwd),
                    returncode=result.returncode,
                    stdout=result.stdout[-4000:],
                    stderr=result.stderr[-4000:],
                )
            )
        )
    return result.stdout.strip()


def git_at(where, *args):
    return command(["git", *args], where)


def stable_sha(path):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    count = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            count += len(chunk)
    after = path.stat()
    require(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
        f"File changed during readback: {path}",
    )
    require(count == before.st_size, f"Short read: {path}")
    return dict(sha256=h.hexdigest(), bytes=count)


def check_hash(path, expected):
    actual = stable_sha(path)
    require(
        actual["sha256"] == expected,
        f"SHA256 mismatch for {path}: expected {expected}, observed {actual['sha256']}",
    )
    return actual


def safe_relative(value):
    p = PurePosixPath(value)
    require(
        not p.is_absolute() and bool(p.parts) and ".." not in p.parts,
        f"Unsafe relative manifest path: {value}",
    )
    return Path(*p.parts)


def latest_publication(path):
    records = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    require(bool(records), "No publication records")
    return records[-1], len(records)


def bundle_header(path):
    prerequisites = []
    refs = {}
    with Path(path).open("rb") as f:
        first = f.readline().decode("utf-8").rstrip()
        require(
            first in ("# v2 git bundle", "# v3 git bundle"), "Unsupported bundle header"
        )
        while True:
            line = f.readline()
            require(bool(line), "Truncated bundle header")
            if line in (b"\n", b"\r\n"):
                break
            s = line.decode("utf-8").rstrip()
            if s.startswith("@"):
                continue
            if s.startswith("-"):
                prerequisites.append(s[1:].split()[0])
            else:
                oid, ref = s.split(" ", 1)
                refs[ref] = oid
    return dict(format=first, prerequisites=prerequisites, refs=refs)


def remote_head():
    lines = git_at(ROOT, "ls-remote", "origin", "refs/heads/" + BR).splitlines()
    pairs = [line.split() for line in lines if line.strip()]
    matched = [oid for oid, ref in pairs if ref == "refs/heads/" + BR]
    require(len(matched) == 1, "Expected one remote benchmark branch")
    return matched[0]


def verify_original_backup_identity():
    prior = BACKUP.parent / "quartz_origin150_direct_decision_backups"
    pubpath = prior / "PUBLICATION150.jsonl"
    if not pubpath.exists():
        return dict(
            status="NOT_AVAILABLE",
            path=str(prior),
            note="Restore prerequisite still comes explicitly from OLD; prior backup identity unavailable.",
        )
    record, n = latest_publication(pubpath)
    require(
        record["head"] == BASE,
        "Original150 latest backup does not identify required BASE",
    )
    manifest = prior / safe_relative(record["manifest"])
    bundle = prior / safe_relative(record["bundle"])
    check_hash(manifest, record["manifest_sha"])
    check_hash(bundle, record["bundle_sha"])
    m = read(manifest)
    require(
        m["head"] == BASE and m["tree"] == record["tree"],
        "Original150 manifest identity mismatch",
    )
    out = dict(
        status="IDENTITY_VERIFIED",
        directory=str(prior),
        publication_records=n,
        publication_sha=sha(pubpath),
        record=record,
        manifest=str(manifest),
        prerequisite_base=m.get("base"),
        bundle_header=bundle_header(bundle),
        scope="Original150 manifest and delta bundle identity checked; its data/history restore is not repeated.",
    )
    prior_receipt = prior / "FINAL_READBACK150.json"
    if prior_receipt.exists():
        out["previous_readback"] = dict(
            path=str(prior_receipt),
            sha256=sha(prior_receipt),
            content=read(prior_receipt),
            status="PRIOR_RECEIPT_READ_ONLY",
        )
    return out


def perform(report, directory):
    pubpath = BACKUP / "PUBLICATION.jsonl"
    pubcheck = stable_sha(pubpath)
    publication, pubcount = latest_publication(pubpath)
    manifestpath = BACKUP / safe_relative(publication["manifest"])
    bundlepath = BACKUP / safe_relative(publication["bundle"])
    check_hash(manifestpath, publication["manifest_sha"])
    check_hash(bundlepath, publication["bundle_sha"])
    manifest = read(manifestpath)
    for k in ("head", "tree", "bundle_sha", "stage"):
        require(manifest[k] == publication[k], f"Manifest/publication mismatch: {k}")
    require(manifest["bundle"] == publication["bundle"], "Bundle filename mismatch")
    require(manifest["base"] == BASE, "Unexpected delta BASE")
    require(
        publication["remote"] == publication["head"],
        "Publication remote receipt mismatch",
    )
    require(
        publication["data_files"] == len(manifest["data"]),
        "Manifest path count mismatch",
    )
    head, tree = manifest["head"], manifest["tree"]
    report.update(
        publication=publication,
        publication_records=pubcount,
        publication_file=str(pubpath),
        publication_sha=pubcheck["sha256"],
        manifest=str(manifestpath),
        manifest_sha=publication["manifest_sha"],
        bundle=str(bundlepath),
        bundle_sha=publication["bundle_sha"],
        head=head,
        tree=tree,
        base=BASE,
    )
    require(
        git_at(ROOT, "branch", "--show-current") == BR,
        "Wrong benchmark worktree branch",
    )
    require(
        git_at(ROOT, "rev-parse", "HEAD") == head,
        "Worktree HEAD is not latest published HEAD",
    )
    require(
        git_at(ROOT, "rev-parse", "HEAD^{tree}") == tree,
        "Worktree tree differs from manifest",
    )
    require(
        not git_at(ROOT, "status", "--porcelain=v1", "--untracked-files=all"),
        "Benchmark worktree is not clean; commit/publish final verifier before readback",
    )
    require(
        git_at(OLD, "rev-parse", "HEAD") == BASE,
        "OLD no longer points at required BASE",
    )
    base_tree = git_at(OLD, "rev-parse", BASE + "^{tree}")
    require(
        remote_head() == head, "Remote benchmark branch differs from published HEAD"
    )
    report["original150_backup"] = verify_original_backup_identity()
    prior = report["original150_backup"]
    if prior["status"] == "IDENTITY_VERIFIED":
        require(
            prior["record"]["tree"] == base_tree,
            "OLD BASE tree differs from original150 backup",
        )
    header = bundle_header(bundlepath)
    require(
        header["prerequisites"] == [BASE],
        "Delta does not have the single declared BASE prerequisite",
    )
    require(header["refs"].get("HEAD") == head, "Bundle HEAD differs from publication")
    report["bundle_header"] = header

    bare = directory / "restore.git"
    command(["git", "init", "--bare", str(bare)], directory)
    git_at(
        bare,
        "fetch",
        "--no-tags",
        "--depth=1",
        OLD.as_uri(),
        BASE + ":refs/heads/prerequisite-base",
    )
    require(
        git_at(bare, "rev-parse", "refs/heads/prerequisite-base") == BASE,
        "Shallow BASE fetch failed",
    )
    require(
        git_at(bare, "rev-parse", BASE + "^{tree}") == base_tree,
        "Restored BASE tree mismatch",
    )
    require(
        git_at(bare, "rev-parse", "--is-shallow-repository") == "true",
        "BASE restore is not shallow",
    )
    require(
        git_at(bare, "rev-list", "--count", "refs/heads/prerequisite-base") == "1",
        "BASE prerequisite unexpectedly contains additional commit history",
    )
    require(
        not (bare / "objects/info/alternates").exists(),
        "Restore unexpectedly depends on an object alternate",
    )
    shallow = (bare / "shallow").read_text().splitlines()
    require(shallow == [BASE], "Unexpected shallow boundary")
    report["prerequisite"] = dict(
        source=str(OLD),
        commit=BASE,
        tree=base_tree,
        method="git fetch --depth=1 file://OLD BASE:refs/heads/prerequisite-base",
        copied_into_isolated_bare_repository=True,
        shallow_boundary=shallow,
        standalone_full_history=False,
        limitation="Latest interim bundle requires BASE. Earlier history/data require original150 and its declared prerequisite chain.",
    )
    git_at(bare, "bundle", "verify", str(bundlepath))
    git_at(bare, "fetch", "--no-tags", str(bundlepath), "HEAD:refs/heads/restored")
    git_at(bare, "symbolic-ref", "HEAD", "refs/heads/restored")
    require(
        git_at(bare, "rev-parse", "HEAD") == head, "Isolated restored HEAD mismatch"
    )
    require(
        git_at(bare, "rev-parse", "HEAD^{tree}") == tree,
        "Isolated restored tree mismatch",
    )
    git_at(bare, "merge-base", "--is-ancestor", BASE, head)
    tracked = {}
    for source in (Path(__file__).resolve(), D / "common.py", D / "FREEZE.json"):
        rel = source.relative_to(ROOT).as_posix()
        blob = subprocess.run(
            ["git", "cat-file", "blob", "HEAD:" + rel],
            cwd=bare,
            capture_output=True,
            check=True,
        ).stdout
        digest = hashlib.sha256(blob).hexdigest()
        require(digest == sha(source), f"Restored tracked source differs: {rel}")
        tracked[rel] = digest
    report["git_restore"] = dict(
        status="VERIFIED_FROM_SHALLOW_BASE",
        repository=str(bare),
        head=head,
        tree=tree,
        object_store_isolated=True,
        tracked_source_readback=tracked,
    )

    objects = BACKUP / "objects"
    unique = sorted(set(manifest["data"].values()))
    require(
        all(re.fullmatch(r"[0-9a-f]{64}", h) for h in unique), "Invalid CAS object name"
    )
    object_checks = {}
    for i, h in enumerate(unique):
        object_checks[h] = check_hash(objects / h, h)
        if (i + 1) % 100 == 0:
            print("CAS_READBACK", i + 1, len(unique), flush=True)
    source_checks = {}
    for i, (rel, h) in enumerate(sorted(manifest["data"].items())):
        source = RUN / safe_relative(rel)
        actual = check_hash(source, h)
        require(
            actual["bytes"] == object_checks[h]["bytes"],
            f"CAS/source size mismatch: {rel}",
        )
        source_checks[rel] = dict(sha256=h, bytes=actual["bytes"])
        if (i + 1) % 250 == 0:
            print("SOURCE_READBACK", i + 1, len(manifest["data"]), flush=True)
    model_map = {
        rel: receipt
        for rel, receipt in source_checks.items()
        if PurePosixPath(rel).parts[0] in ("native", "nn7")
        and PurePosixPath(rel).suffix.lower() in MODEL_SUFFIXES
    }
    native = [rel for rel in model_map if rel.startswith("native/models/")]
    nn7 = [
        rel
        for rel in model_map
        if rel.startswith("nn7/")
        and PurePosixPath(rel).suffix.lower()
        in (".pt", ".pth", ".ckpt", ".safetensors")
    ]
    require(bool(native) and bool(nn7), "Missing actual native or NN7 checkpoint paths")
    selected_by_lane = {}
    for rel in sorted(native):
        selected_by_lane.setdefault(PurePosixPath(rel).parts[2], rel)
    selected = sorted(set(selected_by_lane.values()) | set(nn7))
    restored = []
    for rel in selected:
        h = manifest["data"][rel]
        dest = directory / "models" / safe_relative(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (objects / h).open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        actual = check_hash(dest, h)
        details = {}
        if rel.startswith("native/models/") and dest.suffix == ".bin":
            with dest.open("rb") as f:
                header20 = f.read(20)
            require(
                header20[:8] == b"QZ139MLP", f"Native checkpoint magic mismatch: {rel}"
            )
            dim, hidden, actions = struct.unpack("<III", header20[8:])
            expected = 20 + 4 * (
                hidden * dim + hidden + actions * hidden + actions + hidden + 1
            )
            require(
                actual["bytes"] == expected, f"Native checkpoint length mismatch: {rel}"
            )
            details = dict(
                format="QZ139MLP", input_dim=dim, hidden_dim=hidden, actions=actions
            )
        elif rel.startswith("nn7/") and zipfile.is_zipfile(dest):
            with zipfile.ZipFile(dest) as z:
                require(
                    z.testzip() is None, f"NN7 checkpoint archive CRC failure: {rel}"
                )
                details = dict(format="torch_zip", archive_entries=len(z.infolist()))
        restored.append(
            dict(
                source_relative=rel,
                restored_path=str(dest),
                sha256=h,
                bytes=actual["bytes"],
                format_check=details,
            )
        )
    report["cas"] = dict(
        objects_verified=len(unique),
        bytes=sum(x["bytes"] for x in object_checks.values()),
        method="stream SHA256, 1 MiB chunks; each unique referenced object read",
        objects=object_checks,
    )
    report["source_paths"] = dict(
        paths_verified=len(source_checks),
        method="Every latest-manifest RUN path re-read and compared with CAS SHA and size",
        files=source_checks,
    )
    report["checkpoints"] = dict(
        paths_verified=len(model_map),
        native_trained_paths=len(native),
        nn7_trained_paths=len(nn7),
        unique_objects=len(set(x["sha256"] for x in model_map.values())),
        all_path_sha_mapping_verified=model_map,
        physically_restored=restored,
        selection="One sorted native checkpoint per lane plus every NN7 checkpoint; all other checkpoint path/CAS mappings were stream-verified.",
        copied_bytes=sum(r["bytes"] for r in restored),
    )

    verify_inputs()
    require(
        stable_sha(pubpath) == pubcheck,
        "Publication changed during readback; latest status no longer stable",
    )
    check_hash(manifestpath, publication["manifest_sha"])
    require(
        git_at(ROOT, "rev-parse", "HEAD") == head,
        "Worktree HEAD changed during readback",
    )
    require(
        not git_at(ROOT, "status", "--porcelain=v1", "--untracked-files=all"),
        "Benchmark worktree changed during readback",
    )
    require(remote_head() == head, "Remote branch changed during readback")
    report.update(
        remote=head,
        branch=BR,
        worktree_clean=True,
        verify_inputs="PASS",
        publication_stable=True,
        status="PASS",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run", action="store_true", help="Execute final published-backup readback"
    )
    args = ap.parse_args()
    if not args.run:
        ap.error("Explicit --run required after final commit, backup and publication")
    started = datetime.datetime.now(datetime.timezone.utc)
    directory = (
        BACKUP
        / "readback-restores"
        / (started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10])
    )
    directory.mkdir(parents=True, exist_ok=False)
    final = BACKUP / "FINAL_READBACK.json"
    if final.exists():
        shutil.copyfile(final, directory / "previous_FINAL_READBACK.json")
    report = dict(
        schema="quartz_interim150_final_backup_readback_v1",
        status="RUNNING",
        started_utc=started.isoformat(),
        verifier=str(Path(__file__).resolve()),
        verifier_sha=sha(__file__),
        readback_directory=str(directory),
        deletion_policy="No source, weight, CAS object, bundle or prior readback directory is deleted.",
    )
    try:
        perform(report, directory)
    except Exception as exc:
        report.update(status="FAIL", error=repr(exc), traceback=traceback.format_exc())
    report["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write(directory / "REPORT.json", report)
    write(final, report)
    print(
        json.dumps(
            dict(
                status=report["status"],
                report=str(final),
                report_sha=sha(final),
                readback_directory=str(directory),
                head=report.get("head"),
                tree=report.get("tree"),
                cas_objects=report.get("cas", {}).get("objects_verified"),
                checkpoint_paths=report.get("checkpoints", {}).get("paths_verified"),
                error=report.get("error"),
            ),
            sort_keys=True,
        ),
        flush=True,
    )
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
