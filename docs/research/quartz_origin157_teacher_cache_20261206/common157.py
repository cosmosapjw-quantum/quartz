"""Origin157 identity, cumulative stage backup, publication, and drift anchors."""

from pathlib import Path
import datetime, hashlib, json, math, os, shutil, subprocess, sys

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin157_teacher_cache_run_20261206"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
P156 = ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
BASE = "fabe6098bac219c3242e4b915252bb8b1007ed64"
BRANCH = "research/quartz-origin157-teacher-cache-20261206"
BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin157_backups")
BASE_ARCHIVE = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_consolidated_20261205.tar.gz"
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    os.replace(temp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def initialize_backup():
    BACKUP.mkdir(parents=True, exist_ok=True)
    identity = BACKUP / "BASE157.json"
    if identity.exists():
        value = read(identity)
        assert (BACKUP / value["archive"]).is_file()
        return value
    expected = Path(str(BASE_ARCHIVE) + ".sha256").read_text().split()[0]
    target = BACKUP / BASE_ARCHIVE.name
    assert not target.exists(), "Unpublished backup exists; diagnose before reuse"
    before = BASE_ARCHIVE.stat()
    h = hashlib.sha256()
    with BASE_ARCHIVE.open("rb") as src, target.open("xb") as dst:
        for block in iter(lambda: src.read(4 * 1048576), b""):
            h.update(block)
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    after = BASE_ARCHIVE.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert h.hexdigest() == expected == sha(target)
    receipt = Path(str(BASE_ARCHIVE).removesuffix(".tar.gz") + ".receipt.json")
    shutil.copyfile(receipt, BACKUP / receipt.name)
    assert sha(receipt) == sha(BACKUP / receipt.name)
    result = {
        "schema": "origin157_base_backup/v1",
        "base": BASE,
        "archive": target.name,
        "sha256": expected,
        "bytes": target.stat().st_size,
        "independent_full_readback": True,
        "source": str(BASE_ARCHIVE),
        "source_retained": True,
        "receipt_sha256": sha(receipt),
    }
    write(identity, result)
    print("BASE_BACKUP157", json.dumps(result), flush=True)
    return result


def checkpoint(stage, note, candidate, extra=()):
    assert git("branch", "--show-current") == BRANCH
    order = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
    ledger = D / "STAGES157.jsonl"
    stages = (
        [json.loads(x) for x in ledger.read_text().splitlines()]
        if ledger.exists()
        else []
    )
    assert [x["stage"] for x in stages] == order[: len(stages)]
    published = (
        [
            json.loads(x)["stage"]
            for x in (BACKUP / "PUBLICATION157.jsonl").read_text().splitlines()
        ]
        if (BACKUP / "PUBLICATION157.jsonl").exists()
        else []
    )
    pending = bool(stages and stages[-1]["stage"] == stage and stage not in published)
    assert stage not in published, "already published stage"
    assert pending or stage == order[len(stages)]
    assert (D / (stage + ".md")).is_file(), "A real stage artifact is required"
    anchors = json.loads((P156 / "DRIFT156.jsonl").read_text().splitlines()[0])[
        "anchors"
    ]
    for anchor in anchors:
        b = subprocess.check_output(
            ["git", "show", anchor["commit"] + ":" + anchor["path"]], cwd=ROOT
        )
        assert hashlib.sha256(b).hexdigest() == anchor["sha256"]
    protected = [
        "quartz_idea_foundry_skeleton.zip",
        "quartz_idea_foundry_skeleton.patch",
    ]
    for name in protected:
        assert git("hash-object", name) == git("rev-parse", BASE + ":" + name)
    harness = read(D / "MATHHARNESS157.json")
    cid = "N157-" + stage
    assert (
        candidate["equation"] and candidate["consumer"] and candidate["novelty_scope"]
    )
    title = f"research(origin157 {stage}): {note[:85]}"
    if not pending:
        assert cid not in harness["candidates"]
        values = [
            harness["parent"]["candidates"][k].get("log_priority", 0.0)
            for k in candidate.get("lineage", [])
            if k in harness["parent"]["candidates"]
        ]
        prior = 0.25 * sum(values) / len(values) if values else 0.0
        harness["candidates"][cid] = {
            "stage": stage,
            **candidate,
            "empirical_events": [],
            "initial_log_priority": prior,
            "log_priority": prior,
        }
        n = len(harness["candidates"])
        maximum = max(x["log_priority"] for x in harness["candidates"].values())
        denom = sum(
            math.exp(x["log_priority"] - maximum)
            for x in harness["candidates"].values()
        )
        for item in harness["candidates"].values():
            item["proposal_weight"] = (
                0.2 / n + 0.8 * math.exp(item["log_priority"] - maximum) / denom
            )
        write(D / "MATHHARNESS157.json", harness)
        if (BACKUP / "PUBLICATION157.jsonl").exists():
            shutil.copyfile(BACKUP / "PUBLICATION157.jsonl", D / "PUBLICATION157.jsonl")
        record = {
            "stage": stage,
            "note": note,
            "candidate": cid,
            "artifact_sha256": sha(D / (stage + ".md")),
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        with ledger.open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        with (D / "DRIFT157.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "stage": stage,
                        "anchors": anchors,
                        "protected_bytes": True,
                        "mission": "root decision quality per complete compute; ordinary interior PUCT; native multi-rule games",
                        "application": "teacher M to shared F deployment; protected cached head; horizon-conditioned binding",
                        "P2_status": "original Gomoku7 30% NN-evaluation plus NI criterion remains a separate unpromoted target",
                    }
                )
                + "\n"
            )
    else:
        assert stages[-1]["note"] == note and cid in harness["candidates"]
    if git("log", "-1", "--format=%s") != title:
        git("add", "--", str(D.relative_to(ROOT)), *extra)
        git("diff", "--cached", "--check")
        git("commit", "-m", title)
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    base = read(BACKUP / "BASE157.json")
    bundle = BACKUP / f"{stage}-{head[:12]}.bundle"
    git("bundle", "create", str(bundle), "HEAD", "^" + BASE)
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    objects = BACKUP / "objects"
    objects.mkdir(exist_ok=True)
    files = {}
    if RUN.exists():
        for path in sorted(RUN.rglob("*")):
            if (
                not path.is_file()
                or path.is_symlink()
                or path.suffix == ".partial"
                or "__pycache__" in path.parts
            ):
                continue
            before = path.stat()
            digest = sha(path)
            obj = objects / digest
            if not obj.exists():
                with path.open("rb") as src, obj.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
                assert sha(obj) == digest
            after = path.stat()
            assert (before.st_size, before.st_mtime_ns) == (
                after.st_size,
                after.st_mtime_ns,
            )
            files[str(path.relative_to(RUN))] = {
                "sha256": digest,
                "bytes": after.st_size,
                "mode": after.st_mode & 0o777,
            }
    manifest = BACKUP / f"MANIFEST-{stage}.json"
    value = {
        "stage": stage,
        "head": head,
        "tree": tree,
        "base": base,
        "bundle": bundle.name,
        "bundle_sha256": sha(bundle),
        "raw_files": files,
        "raw_policy": "new immutable objects fully read back; existing hash-named bytes retained; final all-object readback",
        "git_restore": "restore consolidated base archive, then fetch cumulative bundle HEAD",
    }
    write(manifest, value)
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    assert git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == head
    publication = BACKUP / "PUBLICATION157.jsonl"
    history = (
        [json.loads(x) for x in publication.read_text().splitlines()]
        if publication.exists()
        else []
    )
    removed = []
    for previous in history:
        old = BACKUP / previous["bundle"]
        if not old.exists():
            continue
        assert sha(old) == previous["bundle_sha256"]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", previous["head"], head],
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
        "removed_duplicate_cumulative_bundles": removed,
    }
    with publication.open("a") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")
    print("CHECKPOINT157", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "init-backup":
        initialize_backup()
    else:
        checkpoint(
            sys.argv[1], sys.argv[2], read(D / "CANDIDATES157.json")[sys.argv[1]]
        )
