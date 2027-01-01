"""Origin160 identities, ordered stage admissions, publication and incremental backups.

Adapted from common159.py. Differences: the parent is the published Origin159 final
attestation head, the candidate lineage is looked up in MATHHARNESS159, raw objects
identical to an Origin159 object are referenced in the retained parent159 store, and
SOURCE_PATHS lists the Rust files changed in Origin160.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes, datetime, hashlib, json, math, os, shutil, subprocess, sys, time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin160_complete_cost_run_20261207"
P159 = ROOT / "docs/research/quartz_origin159_compact_search_20261207"
P158 = ROOT / "docs/research/quartz_origin158_variance_reuse_20261206"
P156 = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin160_backups")
PARENT_BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin159_backups")
BASE = "fabe6098bac219c3242e4b915252bb8b1007ed64"
PARENT = "f7d048d30bf24546134adc65815457c2cff8bb7c"
PARENT_TREE = "fc7c09ddcc7b549f1f0c60a50bd23b39907fa97c"
PARENT_HARNESS_SHA = "4804849cd0eed76c962db209a7a3a104fca7a6fc6386ffb358348bb0fd39c4a3"
BRANCH = "research/quartz-origin160-complete-cost-20261207"
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
SOURCE_PATHS = (
    "src/mcts/memory152.rs",
    "src/mcts/memory153.rs",
    "src/mcts/memory154.rs",
    "src/mcts/hetero139_nn.rs",
)  # Rust files changed in Origin160 (C02)
RAW_EXCLUDED_TOP = ("cargo_target", "cargo_target_head")
TRAILER = (
    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
    "Claude-Session: https://claude.ai/code/session_01SQWgxnt2hik6WEqCFqmeTC"
)
MISSION = (
    "root decision quality per whole paid compute; ordinary interior PUCT; "
    "the complete per-iteration cost (tree, state, features, forward) judged at unchanged "
    "decisions and at equal complete CPU"
)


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
        "RESTORE159.json": "f5b55a84dd0bdd22a6ee2d9da7ad89816ff4b64e43a23fbca2f81a16f6bd8903",
        "MANIFEST-FINAL_ATTESTATION.json": "9db4a62a7378c0a139612848f99c900ccbf3a83636bef7aaa72de6765cbeec18",
        "PACKAGE159.json": "f4e95138c5017f5af528f7cc565f81377aa251d01579587def3741cb6dde1954",
    }
    for name, digest in parent_ids.items():
        assert sha(PARENT_BACKUP / name) == digest, name
    assert (
        sha(P159 / "FINAL_ATTESTATION159.json")
        == "f187214c2c93aba0e0272c0f3e090d1b06a6ca31a6b9c1a65619802fd30dea55"
    )
    parent = read(PARENT_BACKUP / "MANIFEST-FINAL_ATTESTATION.json")
    assert parent["head"] == PARENT and parent["tree"] == PARENT_TREE
    assert sha(PARENT_BACKUP / parent["bundle"]) == parent["bundle_sha256"]
    assert sha(P159 / "MATHHARNESS159.json") == PARENT_HARNESS_SHA
    value = {
        "schema": "origin160_parent_dependency/v1",
        "parent_head": PARENT,
        "parent_tree": PARENT_TREE,
        "parent_backup": str(PARENT_BACKUP),
        "parent_receipts": parent_ids,
        "parent_bundle": parent["bundle"],
        "parent_bundle_sha256": parent["bundle_sha256"],
        "grandparent": parent["parent"],
        "reuse_scope": "Origin159 restore check (C10, all 18,218 raw entries re-hashed) reused; current receipt, manifest and bundle identities are checked. No repeated claim of a new parent all-object readback.",
        "restore_order": "consolidated original base, Origin157/158/159 bundles and raw stores, then latest Origin160 incremental bundle and raw manifest",
        "parent_artifacts_retained_as_dependencies": True,
    }
    target = BACKUP / "BASE160.json"
    if target.exists():
        assert read(target) == value
    else:
        write(target, value)
        sync_directory(BACKUP)
    write(D / "PARENT160.json", value)
    if not (D / "MATHHARNESS160.json").exists():
        write(
            D / "MATHHARNESS160.json",
            {
                "schema": "origin160_stage_registry/v1",
                "parent": {
                    "path": str((P159 / "MATHHARNESS159.json").relative_to(ROOT)),
                    "sha256": PARENT_HARNESS_SHA,
                },
                "candidates": {},
                "namespace_state": "pending current-consumer evidence; inherited159 empirical evidence enters named compatible priors, not new credit",
            },
        )
    if not (D / "CANDIDATES160.json").exists():
        write(D / "CANDIDATES160.json", {})
    print(
        "INITIALIZED160",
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
    ledger = rows(D / "STAGES160.jsonl")
    published = rows(BACKUP / "PUBLICATION160.jsonl")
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
    candidate = read(D / "CANDIDATES160.json")[stage]
    for field in ("equation", "consumer", "novelty_scope", "mission_link"):
        assert candidate.get(field), field
    anchors = anchor_check()
    h = read(D / "MATHHARNESS160.json")
    parent = read(P159 / "MATHHARNESS159.json")
    cid = "N160-" + stage
    assert cid not in h["candidates"]
    parents = candidate.get("lineage", [])
    assert all(k in parent["candidates"] for k in parents), (
        "direct prior parents must be159 candidates"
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
    write(D / "MATHHARNESS160.json", h)
    if (BACKUP / "PUBLICATION160.jsonl").exists():
        shutil.copyfile(BACKUP / "PUBLICATION160.jsonl", D / "PUBLICATION160.jsonl")
    record = {
        "stage": stage,
        "note": note,
        "candidate": cid,
        "artifact_sha256": sha(artifact),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    append(D / "STAGES160.jsonl", record)
    append(
        D / "DRIFT160.jsonl",
        {
            "stage": stage,
            "anchors": anchors,
            "protected_bytes": True,
            "mission": MISSION,
            "mission_link": candidate["mission_link"],
            "application": "complete per-iteration cost at unchanged decisions, size-quality frontier with held-out selection, derivative-free teacher selection, low-budget prior temperature, jitter-aware regime budgets",
            "P2_status": "Gomoku7 >=30% NN-evaluation reduction plus original preregistered noninferiority remains separate and unpromoted",
        },
    )
    return record


def snapshot_raw():
    """C01 change: a file whose bytes change while it is hashed (an active log or receipt writer),
    or that disappears during the walk (pending_ prefix renamed to its final name), is not
    entered with a torn digest; it is listed as deferred and captured by a later manifest."""
    objects = BACKUP / "objects"
    objects.mkdir(exist_ok=True)
    files = {}
    new = []
    deferred = []
    for path in sorted(RUN.rglob("*")):
        relative = path.relative_to(RUN)
        if relative.parts[0] in RAW_EXCLUDED_TOP:
            continue
        if path.name.endswith(".partial") or any(
            part.startswith("pending_") for part in relative.parts
        ):
            continue
        try:
            if not path.is_file() or path.is_symlink() or "__pycache__" in path.parts:
                continue
            before = path.stat()
            digest = sha(path)
            after = path.stat()
        except FileNotFoundError:
            deferred.append({"path": str(relative), "reason": "vanished during walk"})
            continue
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            deferred.append({"path": str(relative), "reason": "changed while hashed"})
            continue
        parent = PARENT_BACKUP / "objects" / digest
        obj = objects / digest
        store = "origin160"
        if parent.is_file():
            assert parent.stat().st_size == after.st_size
            store = "parent159"
        elif not obj.exists():
            temp = obj.with_name(obj.name + ".partial")
            if temp.exists():
                temp.unlink()
            copied = hashlib.sha256()
            with path.open("rb") as src, temp.open("xb") as dst:
                for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                    copied.update(block)
                    dst.write(block)
            if copied.hexdigest() != digest:  # changed between hashing and copying
                temp.unlink()
                deferred.append(
                    {"path": str(relative), "reason": "changed while copied"}
                )
                continue
            os.replace(temp, obj)
            new.append(obj)
        else:
            assert obj.stat().st_size == after.st_size
        files[str(relative)] = {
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
        "excluded_top_level": list(RAW_EXCLUDED_TOP),
        "deferred_active_files": deferred,
        "parent_store_reuse": "identical SHA-addressed parent objects; dependent on retained verified159 store",
    }


def checkpoint(stage, note):
    """Serialized: overlapping invocations raced in R07-R09 (see PUBLICATION_REPAIR159.json)."""
    import fcntl

    with (ROOT.parent / ".quartz160_checkpoint.lock").open(
        "w"
    ) as lock:  # local filesystem lock
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _checkpoint(stage, note)


def _checkpoint(stage, note):
    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    record = admit(stage, note)
    title = f"research(origin160 {stage}): {note[:85]}"
    if git("log", "-1", "--format=%s") != title:
        git("add", "--", str(D.relative_to(ROOT)), *SOURCE_PATHS)
        git("diff", "--cached", "--check")
        git("commit", "-m", title, "-m", TRAILER)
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
        "schema": "origin160_stage_backup/v1",
        "stage": stage,
        "head": head,
        "tree": tree,
        "parent": read(BACKUP / "BASE160.json"),
        "bundle": bundle.name,
        "bundle_sha256": sha(bundle),
        "raw_files": files,
        "readback": readback,
        "stores": {
            "origin160": str(BACKUP / "objects"),
            "parent159": str(PARENT_BACKUP / "objects"),
        },
        "restore": "restore verified parent159 source then fetch this incremental bundle HEAD and materialize each raw entry from its named store",
    }
    write(manifest, value)
    sync_directory(BACKUP)
    assert read(manifest) == value
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    assert git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == head
    removed = []
    for prior in rows(BACKUP / "PUBLICATION160.jsonl"):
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
        "backup_cpu_seconds": time.process_time() - cpu0,
        "backup_wall_seconds": time.perf_counter() - wall0,
        "cost_scope": "publication and backup only; not scientific computation",
    }
    append(BACKUP / "PUBLICATION160.jsonl", result)
    sync_directory(BACKUP)
    print("CHECKPOINT160", json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "init":
        initialize()
    elif sys.argv[1] == "admit":
        admit(sys.argv[2], sys.argv[3])
    else:
        checkpoint(sys.argv[1], sys.argv[2])
