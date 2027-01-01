"""Origin163 identities, ordered stage admissions, publication and incremental backups.

Adapted from common162.py. Differences: the parent is the published Origin162 final
attestation head (aa09c005), the candidate lineage is looked up in MATHHARNESS162,
raw objects identical to an Origin162 object are referenced in the retained parent162
store, and every admission requires per-stage novelty/significance, production-readiness
and convergence judgments (JUDGMENTS163.jsonl).
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes, datetime, hashlib, json, math, os, shutil, subprocess, sys, time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin163_fanout_gate_lazy_run_20261208"
P162 = ROOT / "docs/research/quartz_origin162_decision_rule_20261208"
P161 = ROOT / "docs/research/quartz_origin161_distill_deploy_20261207"
P160 = ROOT / "docs/research/quartz_origin160_complete_cost_20261207"
P159 = ROOT / "docs/research/quartz_origin159_compact_search_20261207"
P158 = ROOT / "docs/research/quartz_origin158_variance_reuse_20261206"
P156 = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin163_backups")
PARENT_BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin162_backups")
BASE = "fabe6098bac219c3242e4b915252bb8b1007ed64"
PARENT = "aa09c0055274b1b2cb782acc2a2fbdca8ba533f3"
PARENT_TREE = "ac2334c096e13b3457e4842f7b057927c73bd686"
PARENT_HARNESS_SHA = "33655921e121dcbf06f28688797ddbc2d01b21424c437ff78e7604e0a2eb69f2"
BRANCH = "research/quartz-origin163-fanout-gate-lazy-20261208"
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
SOURCE_PATHS = (
    "src/mcts/tie162.rs",
    "src/mcts/tt.rs",
    "src/mcts/memory154.rs",
    "src/mcts/mod.rs",
)
RAW_EXCLUDED_TOP = (
    "cargo_target",
    "cargo_target_head",
    "cargo_target163",
    "cargo_target163_test",
    "cargo_target163_c08",
    "src163_c08",
)
TRAILER = (
    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
    "Antigravity-Session: conversation://dcbad5e1-0ae4-470e-9529-680a6c551d8e"
)
MISSION = (
    "root decision quality per whole paid compute; ordinary interior PUCT; "
    "side-balanced network repair of the fan-out lanes, a low-load production gate with per-lane timing "
    "and game-loss bounds, large-board lazy transposition-table buckets without regression, post-repair "
    "final-move rule check, and replicate-stable student selection, judged at equal complete CPU"
)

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
        [
            json.loads(line)
            for line in Path(path).read_text().splitlines()
            if line.strip()
        ]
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
        "RESTORE162_FINAL_ATTESTATION.json": "116a8bc4de8c8ac74bc7d592cbd15aca197bab3dfbfb1f617cb80c8c5b7fce59",
        "MANIFEST-FINAL_ATTESTATION.json": "670601fbdbfdba4558abfb4761e04f0454ca584e1f5f2ad044ae2206c3600bdc",
        "PACKAGE162.json": "606ca82345c431b14dd726af2f5413a38fe860f25efa226a8e6e250adcd0e3ca",
    }
    for name, digest in parent_ids.items():
        assert sha(PARENT_BACKUP / name) == digest, name
    assert (
        sha(P162 / "FINAL_ATTESTATION162.json")
        == "16de325e755157319160a4731b5304b5c1bd3c16cfd022bc04bf97ec5666b232"
    )
    parent = read(PARENT_BACKUP / "MANIFEST-FINAL_ATTESTATION.json")
    assert parent["head"] == PARENT and parent["tree"] == PARENT_TREE
    assert sha(PARENT_BACKUP / parent["bundle"]) == parent["bundle_sha256"]
    assert sha(P162 / "MATHHARNESS162.json") == PARENT_HARNESS_SHA
    value = {
        "schema": "origin163_parent_dependency/v1",
        "parent_head": PARENT,
        "parent_tree": PARENT_TREE,
        "parent_backup": str(PARENT_BACKUP),
        "parent_receipts": parent_ids,
        "parent_bundle": parent["bundle"],
        "parent_bundle_sha256": parent["bundle_sha256"],
        "grandparent": parent["parent"],
        "reuse_scope": "Origin162 final restore check (FINAL_ATTESTATION bundle, all raw entries re-hashed before the C10 bundle was removed) reused; current receipt, manifest and bundle identities are checked. No repeated claim of a new parent all-object readback.",
        "restore_order": "consolidated original base, Origin157-162 bundles and raw stores, then latest Origin163 incremental bundle and raw manifest",
        "parent_artifacts_retained_as_dependencies": True,
    }
    target = BACKUP / "BASE163.json"
    if target.exists():
        assert read(target) == value
    else:
        write(target, value)
        sync_directory(BACKUP)
    write(D / "PARENT163.json", value)
    if not (D / "MATHHARNESS163.json").exists():
        write(
            D / "MATHHARNESS163.json",
            {
                "schema": "origin163_stage_registry/v1",
                "parent": {
                    "path": str((P162 / "MATHHARNESS162.json").relative_to(ROOT)),
                    "sha256": PARENT_HARNESS_SHA,
                },
                "candidates": {},
                "namespace_state": "pending current-consumer evidence; inherited162 empirical evidence enters named compatible priors, not new credit",
            },
        )
    if not (D / "CANDIDATES163.json").exists():
        write(D / "CANDIDATES163.json", {})
    print(
        "INITIALIZED163",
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
    ledger = rows(D / "STAGES163.jsonl")
    published = rows(BACKUP / "PUBLICATION163.jsonl")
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
    candidate = read(D / "CANDIDATES163.json")[stage]
    for field in ("equation", "consumer", "novelty_scope", "mission_link", "reserves"):
        assert candidate.get(field), field
    judged = judgment(stage, candidate, artifact)
    anchors = anchor_check()
    h = read(D / "MATHHARNESS163.json")
    parent = read(P162 / "MATHHARNESS162.json")
    cid = "N163-" + stage
    assert cid not in h["candidates"]
    parents = candidate.get("lineage", [])
    assert parents and all(k in parent["candidates"] for k in parents), (
        "direct prior parents must be non-empty 162 candidates"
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
    write(D / "MATHHARNESS163.json", h)
    if (BACKUP / "PUBLICATION163.jsonl").exists():
        shutil.copyfile(BACKUP / "PUBLICATION163.jsonl", D / "PUBLICATION163.jsonl")
    record = {
        "stage": stage,
        "note": note,
        "candidate": cid,
        "artifact_sha256": sha(artifact),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    append(D / "STAGES163.jsonl", record)
    append(D / "JUDGMENTS163.jsonl", judged)
    append(
        D / "DRIFT163.jsonl",
        {
            "stage": stage,
            "anchors": anchors,
            "protected_bytes": True,
            "mission": MISSION,
            "mission_link": candidate["mission_link"],
            "application": "fan-out lane side-balanced GPU network repair with target regeneration, revised low-load production gate with per-lane timing and game-loss bounds, prefetch-kept and bucket-reusing lazy transposition table, post-repair final-move rule evaluation, 20000-replicate Holm selection stability",
            "P2_status": "Gomoku7 >=30% NN-evaluation reduction plus original preregistered noninferiority remains separate and unpromoted",
        },
    )
    return record


def snapshot_raw():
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
        store = "origin163"
        if parent.is_file():
            assert parent.stat().st_size == after.st_size
            store = "parent162"
        elif not obj.exists():
            temp = obj.with_name(obj.name + ".partial")
            if temp.exists():
                temp.unlink()
            copied = hashlib.sha256()
            with path.open("rb") as src, temp.open("xb") as dst:
                for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                    copied.update(block)
                    dst.write(block)
            if copied.hexdigest() != digest:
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
        "parent_store_reuse": "identical SHA-addressed parent objects; dependent on retained verified162 store",
    }


def checkpoint(stage, note):
    import fcntl

    with (ROOT.parent / ".quartz163_checkpoint.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _checkpoint(stage, note)


def _checkpoint(stage, note):
    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    record = admit(stage, note)
    title = f"research(origin163 {stage}): {note[:85]}"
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
        "schema": "origin163_stage_backup/v1",
        "stage": stage,
        "head": head,
        "tree": tree,
        "parent": read(BACKUP / "BASE163.json"),
        "bundle": bundle.name,
        "bundle_sha256": sha(bundle),
        "raw_files": files,
        "readback": readback,
        "stores": {
            "origin163": str(BACKUP / "objects"),
            "parent162": str(PARENT_BACKUP / "objects"),
        },
        "restore": "restore verified parent162 source then fetch this incremental bundle HEAD and materialize each raw entry from its named store",
    }
    write(manifest, value)
    sync_directory(BACKUP)
    assert read(manifest) == value
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    assert git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == head
    removed = []
    for prior in rows(BACKUP / "PUBLICATION163.jsonl"):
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
    append(BACKUP / "PUBLICATION163.jsonl", result)
    sync_directory(BACKUP)
    print("CHECKPOINT163", json.dumps(result, sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "init":
        initialize()
    elif sys.argv[1] == "admit":
        admit(sys.argv[2], sys.argv[3])
    else:
        checkpoint(sys.argv[1], sys.argv[2])
