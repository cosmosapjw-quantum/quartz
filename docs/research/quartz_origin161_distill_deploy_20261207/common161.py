"""Origin161 identities, ordered stage admissions, publication and incremental backups.

Adapted from common160.py. Differences: the parent is the published Origin160 final
attestation head, the candidate lineage is looked up in MATHHARNESS160, raw objects
identical to an Origin160 object are referenced in the retained parent160 store, and
every admission requires the per-stage novelty/significance, production-readiness and
convergence judgments (JUDGMENTS161.jsonl).
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes, datetime, hashlib, json, math, os, shutil, subprocess, sys, time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin161_distill_deploy_run_20261207"
P160 = ROOT / "docs/research/quartz_origin160_complete_cost_20261207"
P159 = ROOT / "docs/research/quartz_origin159_compact_search_20261207"
P158 = ROOT / "docs/research/quartz_origin158_variance_reuse_20261206"
P156 = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin161_backups")
PARENT_BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin160_backups")
BASE = "fabe6098bac219c3242e4b915252bb8b1007ed64"
PARENT = "57ece99d2d9819515a74b45ac2a8552c1c4d014c"
PARENT_TREE = "0c7669fcfed09d1ae30e717b80356bbc467b8b1d"
PARENT_HARNESS_SHA = "7c29b42a93f366e417f6e55143d3292efff25e582cd19cc42d15271664534e5b"
BRANCH = "research/quartz-origin161-distill-deploy-20261207"
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
SOURCE_PATHS = (
    "src/main.rs",
    "src/mcts/memory152.rs",
    "src/mcts/memory153.rs",
    "src/mcts/memory154.rs",
    "src/mcts/memory155.rs",
    "src/mcts/hetero139_nn.rs",
)  # Rust files changed in Origin161 (C02)
RAW_EXCLUDED_TOP = (
    "cargo_target",
    "cargo_target_head",
    "cargo_target161",
    "cargo_target161_c08",
    "src161_c08",
)  # build trees and the clean source export; binaries are kept in native161/
TRAILER = (
    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
    "Claude-Session: https://claude.ai/code/session_01SQWgxnt2hik6WEqCFqmeTC"
)
MISSION = (
    "root decision quality per whole paid compute; ordinary interior PUCT; "
    "deployable search-cost reductions at unchanged decisions and student quality against a "
    "non-overfitted comparator, judged at equal complete CPU"
)

# Per-stage judgments required by the Origin161 request (frozen rubric: R01, CONTRACT161).
JUDGMENT_CODES = {
    "novelty": ("N0", "N1", "N2", "N3"),
    "significance": ("S0", "S1", "S2", "S3"),
    "deploy": ("D0", "D1", "D2", "D3"),
    "convergence": ("exploring", "narrowing", "converging", "converged"),
}
JUDGMENT_SECTIONS = (
    "## Novelty and significance",
    "## Production readiness",
    "## Convergence",
)


def judgment(stage, candidate, artifact):
    text = Path(artifact).read_text()
    missing = [s for s in JUDGMENT_SECTIONS if s not in text]
    assert not missing, ("stage artifact lacks judgment sections", missing)
    j = candidate.get("judgment") or {}
    for key, codes in JUDGMENT_CODES.items():
        assert str(j.get(key, "")).split(":")[0].strip() in codes, (
            "judgment code",
            key,
            j.get(key),
        )
    assert j.get("rationale"), "judgment rationale required"
    return {
        "stage": stage,
        **{k: j[k] for k in JUDGMENT_CODES},
        "rationale": j["rationale"],
        "artifact_sha256": sha(artifact),
    }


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
        "RESTORE160_FINAL_ATTESTATION.json": "9b9699eb3b4228c2bcdf7873086395c5e594194c75bb09a5cc360bebbf76dab7",
        "MANIFEST-FINAL_ATTESTATION.json": "df83658454a7f16b8425bfd5bb3dbf2ad67335663144733c5b47b4cb0388ff65",
        "PACKAGE160.json": "ae8fab4461e650ffe5d520fe1fa4f143665c87a2f42f0174223268fae5134777",
    }
    for name, digest in parent_ids.items():
        assert sha(PARENT_BACKUP / name) == digest, name
    assert (
        sha(P160 / "FINAL_ATTESTATION160.json")
        == "99050d959d6404d37779b33766100ad396dfaaf3c879e6bf9dc85632525ac70b"
    )
    parent = read(PARENT_BACKUP / "MANIFEST-FINAL_ATTESTATION.json")
    assert parent["head"] == PARENT and parent["tree"] == PARENT_TREE
    assert sha(PARENT_BACKUP / parent["bundle"]) == parent["bundle_sha256"]
    assert sha(P160 / "MATHHARNESS160.json") == PARENT_HARNESS_SHA
    value = {
        "schema": "origin161_parent_dependency/v1",
        "parent_head": PARENT,
        "parent_tree": PARENT_TREE,
        "parent_backup": str(PARENT_BACKUP),
        "parent_receipts": parent_ids,
        "parent_bundle": parent["bundle"],
        "parent_bundle_sha256": parent["bundle_sha256"],
        "grandparent": parent["parent"],
        "reuse_scope": "Origin160 final restore check (FINAL_ATTESTATION bundle, all 4,963 raw entries re-hashed before the C10 bundle was removed) reused; current receipt, manifest and bundle identities are checked. No repeated claim of a new parent all-object readback.",
        "restore_order": "consolidated original base, Origin157-160 bundles and raw stores, then latest Origin161 incremental bundle and raw manifest",
        "parent_artifacts_retained_as_dependencies": True,
    }
    target = BACKUP / "BASE161.json"
    if target.exists():
        assert read(target) == value
    else:
        write(target, value)
        sync_directory(BACKUP)
    write(D / "PARENT161.json", value)
    if not (D / "MATHHARNESS161.json").exists():
        write(
            D / "MATHHARNESS161.json",
            {
                "schema": "origin161_stage_registry/v1",
                "parent": {
                    "path": str((P160 / "MATHHARNESS160.json").relative_to(ROOT)),
                    "sha256": PARENT_HARNESS_SHA,
                },
                "candidates": {},
                "namespace_state": "pending current-consumer evidence; inherited160 empirical evidence enters named compatible priors, not new credit",
            },
        )
    if not (D / "CANDIDATES161.json").exists():
        write(D / "CANDIDATES161.json", {})
    print(
        "INITIALIZED161",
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
    ledger = rows(D / "STAGES161.jsonl")
    published = rows(BACKUP / "PUBLICATION161.jsonl")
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
    candidate = read(D / "CANDIDATES161.json")[stage]
    for field in ("equation", "consumer", "novelty_scope", "mission_link"):
        assert candidate.get(field), field
    judged = judgment(stage, candidate, artifact)
    anchors = anchor_check()
    h = read(D / "MATHHARNESS161.json")
    parent = read(P160 / "MATHHARNESS160.json")
    cid = "N161-" + stage
    assert cid not in h["candidates"]
    parents = candidate.get("lineage", [])
    assert all(k in parent["candidates"] for k in parents), (
        "direct prior parents must be 160 candidates"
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
    write(D / "MATHHARNESS161.json", h)
    if (BACKUP / "PUBLICATION161.jsonl").exists():
        shutil.copyfile(BACKUP / "PUBLICATION161.jsonl", D / "PUBLICATION161.jsonl")
    record = {
        "stage": stage,
        "note": note,
        "candidate": cid,
        "artifact_sha256": sha(artifact),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    append(D / "STAGES161.jsonl", record)
    append(D / "JUDGMENTS161.jsonl", judged)
    append(
        D / "DRIFT161.jsonl",
        {
            "stage": stage,
            "anchors": anchors,
            "protected_bytes": True,
            "mission": MISSION,
            "mission_link": candidate["mission_link"],
            "application": "robust deadline controller, allocator residency for the per-query entry segment, fresh cost profile, frontier with disjoint stopping rows and step-down selection, GPU distillation of small students, upward width frontier, deploy gate, research-convergence audit",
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
        store = "origin161"
        if parent.is_file():
            assert parent.stat().st_size == after.st_size
            store = "parent160"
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
        "parent_store_reuse": "identical SHA-addressed parent objects; dependent on retained verified160 store",
    }


def checkpoint(stage, note):
    """Serialized: overlapping invocations raced in R07-R09 (see PUBLICATION_REPAIR159.json)."""
    import fcntl

    with (ROOT.parent / ".quartz161_checkpoint.lock").open(
        "w"
    ) as lock:  # local filesystem lock
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _checkpoint(stage, note)


def _checkpoint(stage, note):
    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    record = admit(stage, note)
    title = f"research(origin161 {stage}): {note[:85]}"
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
        "schema": "origin161_stage_backup/v1",
        "stage": stage,
        "head": head,
        "tree": tree,
        "parent": read(BACKUP / "BASE161.json"),
        "bundle": bundle.name,
        "bundle_sha256": sha(bundle),
        "raw_files": files,
        "readback": readback,
        "stores": {
            "origin161": str(BACKUP / "objects"),
            "parent160": str(PARENT_BACKUP / "objects"),
        },
        "restore": "restore verified parent160 source then fetch this incremental bundle HEAD and materialize each raw entry from its named store",
    }
    write(manifest, value)
    sync_directory(BACKUP)
    assert read(manifest) == value
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    assert git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == head
    removed = []
    for prior in rows(BACKUP / "PUBLICATION161.jsonl"):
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
    append(BACKUP / "PUBLICATION161.jsonl", result)
    sync_directory(BACKUP)
    print("CHECKPOINT161", json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "init":
        initialize()
    elif sys.argv[1] == "admit":
        admit(sys.argv[2], sys.argv[3])
    else:
        checkpoint(sys.argv[1], sys.argv[2])
