"""Origin158 identities, ordered admissions, stage publication and incremental backups."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes, datetime, hashlib, json, math, os, shutil, subprocess, sys

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin158_variance_reuse_run_20261206"
P157 = ROOT / "docs/research/quartz_origin157_teacher_cache_20261206"
P156 = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin158_backups")
PARENT_BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin157_backups")
BASE = "fabe6098bac219c3242e4b915252bb8b1007ed64"
PARENT = "1675e0d1326eb7316f19efa40052017e042fbf47"
PARENT_TREE = "cfcb3dc21e7801d0239ab7490db4f6c360829d5a"
BRANCH = "research/quartz-origin158-variance-reuse-20261206"
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".partial")
    with temp.open("w") as f:
        f.write(
            json.dumps(
                value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, p)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def rows(path):
    return (
        [json.loads(line) for line in Path(path).read_text().splitlines()]
        if Path(path).exists()
        else []
    )


def append(path, value):
    with Path(path).open("a") as f:
        f.write(
            json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.syncfs(fd) != 0:
            raise OSError(
                ctypes.get_errno(), "backup filesystem synchronization failed"
            )
    finally:
        os.close(fd)


def initialize():
    assert git("branch", "--show-current") == BRANCH
    assert git("merge-base", PARENT, "HEAD") == PARENT
    BACKUP.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(exist_ok=True)
    parent_ids = {
        "FINAL_ATTESTATION157.json": "b0c0f86c09c8eaa8da612a5f1d47bd79ea49b3d2a7e84471c4ae3f6b7196146a",
        "RESTORE_C10157.json": "1fc3f15d9268d008c7328284820a36f6f65d23c1015bd401925fb6407e30be82",
        "MANIFEST-C10.json": "45de7e9436d7829fbe87977eb5ca5b1b10c743f9ff16f33a81789f73f678aead",
    }
    for name, digest in parent_ids.items():
        assert sha(PARENT_BACKUP / name) == digest, name
    parent = read(PARENT_BACKUP / "MANIFEST-C10.json")
    assert parent["head"] == PARENT and parent["tree"] == PARENT_TREE
    assert sha(PARENT_BACKUP / parent["bundle"]) == parent["bundle_sha256"]
    assert (
        sha(P157 / "MATHHARNESS157.json")
        == "a6365d9cdef8c106ef3047af1c54a8729cfa94a2f46c90434f794ec8b0bd4fe2"
    )
    value = {
        "schema": "origin158_parent_dependency/v1",
        "parent_head": PARENT,
        "parent_tree": PARENT_TREE,
        "parent_backup": str(PARENT_BACKUP),
        "parent_receipts": parent_ids,
        "parent_bundle": parent["bundle"],
        "parent_bundle_sha256": parent["bundle_sha256"],
        "base_archive": parent["base"],
        "reuse_scope": "Origin157 completed full-CAS restore evidence reused; current receipt, manifest, bundle and imported scientific-object identities are checked. No repeated claim of a new parent all-object readback.",
        "restore_order": "consolidated original base, Origin157 cumulative bundle and raw stores, then latest Origin158 incremental bundle and raw manifest",
        "parent_artifacts_retained_as_dependencies": True,
    }
    target = BACKUP / "BASE158.json"
    if target.exists():
        assert read(target) == value
    else:
        write(target, value)
        sync_directory(BACKUP)
    write(D / "PARENT158.json", value)
    if not (D / "MATHHARNESS158.json").exists():
        write(
            D / "MATHHARNESS158.json",
            {
                "schema": "origin158_stage_registry/v1",
                "parent": {
                    "path": str((P157 / "MATHHARNESS157.json").relative_to(ROOT)),
                    "sha256": sha(P157 / "MATHHARNESS157.json"),
                },
                "candidates": {},
                "namespace_state": "pending current-consumer evidence; inherited157 empirical evidence will enter named compatible priors, not new credit",
            },
        )
    if not (D / "CANDIDATES158.json").exists():
        write(D / "CANDIDATES158.json", {})
    print(
        "INITIALIZED158",
        json.dumps({"parent": PARENT, "backup": str(BACKUP), "branch": BRANCH}),
        flush=True,
    )


def anchor_check():
    anchors = rows(P156 / "DRIFT156.jsonl")[0]["anchors"]
    for item in anchors:
        payload = subprocess.check_output(
            ["git", "show", item["commit"] + ":" + item["path"]], cwd=ROOT
        )
        assert hashlib.sha256(payload).hexdigest() == item["sha256"]
    for name in (
        "quartz_idea_foundry_skeleton.zip",
        "quartz_idea_foundry_skeleton.patch",
    ):
        assert git("hash-object", name) == git("rev-parse", BASE + ":" + name)
    return anchors


def admit(stage, note):
    assert git("branch", "--show-current") == BRANCH
    ledger = rows(D / "STAGES158.jsonl")
    published = rows(BACKUP / "PUBLICATION158.jsonl")
    assert [x["stage"] for x in ledger] == ORDER[: len(ledger)]
    assert [x["stage"] for x in published] == ORDER[: len(published)]
    assert stage not in [x["stage"] for x in published], "already published"
    pending = bool(ledger and ledger[-1]["stage"] == stage)
    artifact = D / (stage + ".md")
    assert artifact.is_file()
    if pending:
        assert (
            ledger[-1]["artifact_sha256"] == sha(artifact)
            and ledger[-1]["note"] == note
        )
        return ledger[-1]
    assert stage == ORDER[len(ledger)]
    candidate = read(D / "CANDIDATES158.json")[stage]
    for field in ("equation", "consumer", "novelty_scope", "mission_link"):
        assert candidate.get(field), field
    anchors = anchor_check()
    h = read(D / "MATHHARNESS158.json")
    parent = read(P157 / "MATHHARNESS157.json")
    cid = "N158-" + stage
    assert cid not in h["candidates"]
    parents = candidate.get("lineage", [])
    assert all(k in parent["candidates"] for k in parents), (
        "direct prior parents must be157 candidates"
    )
    values = [parent["candidates"][k]["log_priority"] for k in parents]
    prior = 0.25 * sum(values) / len(values) if values else 0.0
    h["candidates"][cid] = {
        "stage": stage,
        **candidate,
        "initial_log_priority": prior,
        "log_priority": prior,
        "global_prior_scope": "lineage only; namespace-specific empirical priors are separate",
        "empirical_events": [],
    }
    maximum = max(x["log_priority"] for x in h["candidates"].values())
    n = len(h["candidates"])
    denom = sum(math.exp(x["log_priority"] - maximum) for x in h["candidates"].values())
    for item in h["candidates"].values():
        item["proposal_weight"] = (
            0.2 / n + 0.8 * math.exp(item["log_priority"] - maximum) / denom
        )
    write(D / "MATHHARNESS158.json", h)
    if (BACKUP / "PUBLICATION158.jsonl").exists():
        shutil.copyfile(BACKUP / "PUBLICATION158.jsonl", D / "PUBLICATION158.jsonl")
    record = {
        "stage": stage,
        "note": note,
        "candidate": cid,
        "artifact_sha256": sha(artifact),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    append(D / "STAGES158.jsonl", record)
    append(
        D / "DRIFT158.jsonl",
        {
            "stage": stage,
            "anchors": anchors,
            "protected_bytes": True,
            "mission": "root decision quality per whole paid compute; ordinary interior PUCT",
            "mission_link": candidate["mission_link"],
            "application": "current-gradient snapshot reuse, separately evaluated teacher transfer and same-evaluator search",
            "P2_status": "Gomoku7 >=30% NN-evaluation reduction plus original preregistered noninferiority remains separate and unpromoted",
        },
    )
    return record


def snapshot_raw():
    objects = BACKUP / "objects"
    objects.mkdir(exist_ok=True)
    files = {}
    new = []
    for path in sorted(RUN.rglob("*")):
        if not path.is_file() or path.is_symlink() or "__pycache__" in path.parts:
            continue
        if path.name.endswith(".partial") or any(
            part.startswith("pending_") for part in path.relative_to(RUN).parts
        ):
            continue
        before = path.stat()
        digest = sha(path)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ), "raw writer active"
        parent = PARENT_BACKUP / "objects" / digest
        obj = objects / digest
        store = "origin158"
        if parent.is_file():
            assert parent.stat().st_size == after.st_size
            store = "parent157"
        elif not obj.exists():
            temp = obj.with_name(obj.name + ".partial")
            assert not temp.exists(), "unresolved partial backup object"
            with path.open("rb") as src, temp.open("xb") as dst:
                shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
            os.replace(temp, obj)
            new.append(obj)
        else:
            assert obj.stat().st_size == after.st_size
        files[str(path.relative_to(RUN))] = {
            "sha256": digest,
            "bytes": after.st_size,
            "mode": after.st_mode & 0o777,
            "store": store,
        }
    sync_directory(BACKUP)

    def check(path):
        assert sha(path) == path.name
        return path.stat().st_size

    with ThreadPoolExecutor(max_workers=4) as pool:
        new_bytes = sum(pool.map(check, new))
    return files, {
        "new_objects": len(new),
        "new_bytes": new_bytes,
        "all_new_objects_post_sync_readback": True,
        "parent_store_reuse": "identical SHA-addressed parent objects; dependent on retained verified157 store",
    }


def checkpoint(stage, note):
    record = admit(stage, note)
    title = f"research(origin158 {stage}): {note[:85]}"
    if git("log", "-1", "--format=%s") != title:
        git("add", "--", str(D.relative_to(ROOT)))
        git("diff", "--cached", "--check")
        git("commit", "-m", title)
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    bundle = BACKUP / f"{stage}-{head[:12]}.bundle"
    if not bundle.exists():
        git("bundle", "create", str(bundle), "HEAD", "^" + PARENT)
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    files, readback = snapshot_raw()
    manifest = BACKUP / f"MANIFEST-{stage}.json"
    value = {
        "schema": "origin158_stage_backup/v1",
        "stage": stage,
        "head": head,
        "tree": tree,
        "parent": read(BACKUP / "BASE158.json"),
        "bundle": bundle.name,
        "bundle_sha256": sha(bundle),
        "raw_files": files,
        "readback": readback,
        "stores": {
            "origin158": str(BACKUP / "objects"),
            "parent157": str(PARENT_BACKUP / "objects"),
        },
        "restore": "restore verified parent157 source then fetch this incremental bundle HEAD and materialize each raw entry from its named store",
    }
    write(manifest, value)
    sync_directory(BACKUP)
    assert read(manifest) == value
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    assert git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == head
    oldrows = rows(BACKUP / "PUBLICATION158.jsonl") + rows(
        BACKUP / "PHASE_PUBLICATION158.jsonl"
    )
    removed = []
    for prior in oldrows:
        old = BACKUP / prior["bundle"]
        if not old.exists():
            continue
        assert sha(old) == prior["bundle_sha256"]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", prior["head"], head],
            cwd=ROOT,
            check=True,
        )
        old.unlink()
        removed.append(old.name)
    result = {
        "stage": stage,
        "head": head,
        "tree": tree,
        "remote_verified": head,
        "bundle": bundle.name,
        "bundle_sha256": value["bundle_sha256"],
        "manifest": manifest.name,
        "manifest_sha256": sha(manifest),
        "raw_files": len(files),
        "raw_bytes": sum(x["bytes"] for x in files.values()),
        "readback": readback,
        "removed_duplicate_cumulative_bundles": removed,
    }
    append(BACKUP / "PUBLICATION158.jsonl", result)
    sync_directory(BACKUP)
    print("CHECKPOINT158", json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "init":
        initialize()
    elif sys.argv[1] == "admit":
        admit(sys.argv[2], sys.argv[3])
    else:
        checkpoint(sys.argv[1], sys.argv[2])
