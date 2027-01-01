from pathlib import Path
import os, sys, json, hashlib, subprocess, time, shutil, datetime

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
OLD = ROOT.parent / "quartz_origin150_direct_decision_20261204"
OD = OLD / "docs/research/quartz_origin150_direct_decision_20261204"
ORUN = ROOT.parent / "quartz_origin150_direct_decision_run_20261204"
RUN = ROOT.parent / "quartz_interim150_adversarial_run_20261204"
BACKUP = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_interim150_adversarial_backups"
)
BASE = "7730cae3b7e15756ede88cab3986d4306997f013"
BR = "benchmark/quartz-interim150-adversarial-20261204"
PY = Path("/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python")
BIN = ORUN / "mcts_demo150"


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
    p.write_text(json.dumps(v, indent=2, sort_keys=True, allow_nan=False) + "\n")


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
            )
        ):
            e.pop(k)
    e.update(
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_NN_CACHE="1",
        QUARTZ_DISABLE_ASYNC_PIPELINE="1",
        QUARTZ_DISABLE_QIPC_SHM="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        P2_RUST_BINARY=str(BIN),
    )
    return e


def verify_inputs():
    f = read(D / "FREEZE.json")
    assert sha(BIN) == f["binary_sha"]
    for p, h in f["sources"].items():
        assert sha(OLD / p) == h, p
    for p, h in f["inputs"].items():
        assert sha(p) == h, p
    assert not subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=OLD, text=True
    ).strip()


def checkpoint(stage, note):
    assert git("branch", "--show-current") == BR
    verify_inputs()
    with (D / "STAGES.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(
                    stage=stage,
                    note=note,
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                )
            )
            + "\n"
        )
    git("add", "--", str(D.relative_to(ROOT)))
    git("diff", "--cached", "--check")
    git("commit", "-m", f"benchmark(interim150 {stage}): {note[:78]}")
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    BACKUP.mkdir(exist_ok=True)
    bundle = BACKUP / f"{stage}-{head[:12]}.bundle"
    git("bundle", "create", str(bundle), "HEAD", "^" + BASE)
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    objs = BACKUP / "objects"
    objs.mkdir(exist_ok=True)
    data = {}
    for p in RUN.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".partial":
            continue
        payload = p.read_bytes()
        h = hashlib.sha256(payload).hexdigest()
        q = objs / h
        if not q.exists():
            q.write_bytes(payload)
        assert sha(q) == h
        data[str(p.relative_to(RUN))] = h
    man = BACKUP / f"MANIFEST-{stage}.json"
    write(
        man,
        dict(
            stage=stage,
            head=head,
            tree=tree,
            base=BASE,
            bundle=bundle.name,
            bundle_sha=sha(bundle),
            data=data,
        ),
    )
    git("push", "origin", "HEAD:refs/heads/" + BR)
    assert git("ls-remote", "origin", "refs/heads/" + BR).split()[0] == head
    pub = BACKUP / "PUBLICATION.jsonl"
    old = [json.loads(x) for x in pub.read_text().splitlines()] if pub.exists() else []
    removed = []
    for z in old:
        p = BACKUP / z["bundle"]
        if not p.exists():
            continue
        assert sha(p) == z["bundle_sha"]
        m = read(BACKUP / z["manifest"])
        assert all(sha(objs / h) == h for h in set(m["data"].values()))
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", z["head"], head],
            cwd=ROOT,
            check=True,
        )
        p.unlink()
        removed.append(p.name)
    out = dict(
        stage=stage,
        head=head,
        tree=tree,
        remote=head,
        bundle=bundle.name,
        bundle_sha=sha(bundle),
        manifest=man.name,
        manifest_sha=sha(man),
        data_files=len(data),
        removed=removed,
    )
    with pub.open("a") as f:
        f.write(json.dumps(out, sort_keys=True) + "\n")
    print("CHECKPOINT", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    checkpoint(sys.argv[1], sys.argv[2])
