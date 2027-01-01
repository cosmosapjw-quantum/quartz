from pathlib import Path
import os, sys, json, hashlib, subprocess, datetime

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin152_adaptive_memory_run_20261204"
PARENT = ROOT.parent / "quartz_origin151_state_learning_20261204"
PD = PARENT / "docs/research/quartz_origin151_state_learning_20261204"
PRUN = ROOT.parent / "quartz_origin151_state_learning_run_20261204"
BASE = "58a044e2588a81ae21e9c52a808b80a93ad117ea"
BR = "research/quartz-origin152-completion-20261204"
BACKUP = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_origin152_adaptive_memory_backups"
)
PY = ROOT / "venv/bin/python"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(v, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def env():
    e = os.environ.copy()
    for k in list(e):
        if k.startswith(
            (
                "QUARTZ_ORIGIN",
                "QUARTZ_MEMORY",
                "QUARTZ_NO_BUY",
                "QUARTZ14",
                "QUARTZ150_",
                "QUARTZ151_",
                "QUARTZ152_",
            )
        ):
            e.pop(k)
    e.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_NN_CACHE="1",
        QUARTZ_DISABLE_ASYNC_PIPELINE="1",
        QUARTZ_DISABLE_QIPC_SHM="1",
    )
    return e


def verify_static():
    assert git("branch", "--show-current") == BR
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PARENT, text=True
        ).strip()
        == BASE
    )
    assert not subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=PARENT, text=True
    ).strip()
    assert (
        sha(PD / "RESULTS151.json")
        == "8777e5cf6544256cb4632854cf1f9cf451b0af44fca39ca70030d65238efcc6b"
    )
    assert (
        sha(PD / "MATHHARNESS151.json")
        == "feb4cc18d463185620d16be9a0181132a3038f69d43bee5d6b22f7e5acbc4003"
    )
    assert (
        sha(PRUN / "mcts_demo151")
        == "42349b37a0659784408d5939421655b3ac663dbbcd142572e266fa5ec3db4d53"
    )
    for p in ("quartz_idea_foundry_skeleton.zip", "quartz_idea_foundry_skeleton.patch"):
        assert git("hash-object", p) == git("rev-parse", BASE + ":" + p)


def checkpoint(stage, note, extra=()):
    verify_static()
    frozen = (
        read(D / "THEORY_FREEZE152.json")
        if (D / "THEORY_FREEZE152.json").exists()
        else None
    )
    anchors = []
    if frozen:
        for a in frozen["anchors"]:
            body = subprocess.check_output(
                ["git", "show", a["commit"] + ":" + a["path"]], cwd=ROOT
            )
            assert hashlib.sha256(body).hexdigest() == a["sha256"]
            anchors.append(dict(a))
    for protected_source in (
        "src/mcts/state151.rs",
        "src/games/go.rs",
        "src/games/chess.rs",
    ):
        assert git("hash-object", protected_source) == git(
            "rev-parse", BASE + ":" + protected_source
        )
    hf = D / "MATHHARNESS152.json"
    hsha = sha(hf) if hf.exists() else None
    stages = D / "STAGES152.jsonl"
    existing = (
        [json.loads(x) for x in stages.read_text().splitlines()]
        if stages.exists()
        else []
    )
    assert stage not in [x["stage"] for x in existing], "stage already journaled"
    drift = D / "DRIFT152.jsonl"
    with drift.open("a") as f:
        f.write(
            json.dumps(
                {
                    "stage": stage,
                    "anchor_identity_checked": anchors,
                    "old151_source_and_binary_protected": True,
                    "changed_tracked_paths": git(
                        "diff", "--name-only", BASE
                    ).splitlines(),
                    "semantic_scope": "owned topology extension; separate controller, fresh counters, real cost; semantic outcome requires stage evidence",
                }
            )
            + "\n"
        )
    git("add", "--", str(D.relative_to(ROOT)), *extra)
    git(
        "diff",
        "--cached",
        "--check",
        "--",
        ".",
        ":(exclude)docs/research/quartz_origin152_adaptive_memory_20261204/figures/*.svg",
    )
    with stages.open("a") as f:
        f.write(
            json.dumps(
                {
                    "stage": stage,
                    "note": note,
                    "mathharness_sha": hsha,
                    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    git("add", "--", str(stages.relative_to(ROOT)))
    git("commit", "-m", f"research(origin152 {stage}): {note[:82]}")
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    BACKUP.mkdir(exist_ok=True)
    objects = BACKUP / "objects"
    objects.mkdir(exist_ok=True)
    bundle = BACKUP / f"{stage}-{head[:12]}.bundle"
    git("bundle", "create", str(bundle), "HEAD", "^" + BASE)
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    data = {}
    for p in RUN.rglob("*"):
        if (
            not p.is_file()
            or "__pycache__" in p.parts
            or "target" in p.parts
            or p.suffix == ".partial"
        ):
            continue
        body = p.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        q = objects / digest
        if not q.exists():
            q.write_bytes(body)
        assert sha(q) == digest
        data[str(p.relative_to(RUN))] = digest
    manifest = BACKUP / f"MANIFEST-{stage}.json"
    write(
        manifest,
        {
            "stage": stage,
            "head": head,
            "tree": tree,
            "base": BASE,
            "bundle": bundle.name,
            "bundle_sha": sha(bundle),
            "data": data,
            "mathharness_sha": hsha,
        },
    )
    git("push", "origin", "HEAD:refs/heads/" + BR)
    assert git("ls-remote", "origin", "refs/heads/" + BR).split()[0] == head
    pub = BACKUP / "PUBLICATION152.jsonl"
    history = (
        [json.loads(x) for x in pub.read_text().splitlines()] if pub.exists() else []
    )
    removed = []
    for old in history:
        b = BACKUP / old["bundle"]
        if not b.exists():
            continue
        assert sha(b) == old["bundle_sha"]
        om = read(BACKUP / old["manifest"])
        assert all(sha(objects / h) == h for h in set(om["data"].values()))
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", old["head"], head],
            cwd=ROOT,
            check=True,
        )
        b.unlink()
        removed.append(b.name)
    result = {
        "stage": stage,
        "head": head,
        "tree": tree,
        "remote": head,
        "bundle": bundle.name,
        "bundle_sha": sha(bundle),
        "manifest": manifest.name,
        "manifest_sha": sha(manifest),
        "data_files": len(data),
        "mathharness_sha": hsha,
        "removed": removed,
    }
    with pub.open("a") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")
    print("CHECKPOINT", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    checkpoint(sys.argv[1], sys.argv[2], sys.argv[3:])
