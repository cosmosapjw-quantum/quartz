from pathlib import Path
import os, sys, json, hashlib, subprocess, datetime

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin151_state_learning_run_20261204"
BASE = "54bc86f45301bb51baab0101cfe648b3dd132d5e"
BR = "research/quartz-origin151-state-learning-20261204"
BACKUP = Path(
    "/home/cosmosapjw/Dropbox/personal_projects/quartz_origin151_state_learning_backups"
)
PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
BD = ROOT / "docs/research/quartz_interim150_adversarial_20261204"
OD = ROOT / "docs/research/quartz_origin150_direct_decision_20261204"
ORUN = ROOT.parent / "quartz_origin150_direct_decision_run_20261204"
OLD_BIN = ORUN / "mcts_demo150"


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
    assert (
        sha(BD / "RESULTS.json")
        == "f88a3a03ccf0d04233f253f68c015f3529ac00e9940e0a30e92f19af0469180b"
    )
    assert (
        sha(OD / "MATHHARNESS150.json")
        == "896c7ed1fa3c43a2f6172f4cda916559614e1f9adbf3ad6b06a27cf63f9a513f"
    )
    assert (
        sha(OLD_BIN)
        == "c44dc7e09d56d935e0bef5269f81e0e29daa46cd98a7cc3342ba605ef51d271a"
    )
    assert git("branch", "--show-current") == BR
    for old, head in [
        (ROOT.parent / "quartz_interim150_adversarial_20261204", BASE),
        (
            ROOT.parent / "quartz_origin150_direct_decision_20261204",
            "7730cae3b7e15756ede88cab3986d4306997f013",
        ),
    ]:
        assert (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=old, text=True
            ).strip()
            == head
        )
        assert not subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=old, text=True
        ).strip()


def checkpoint(stage, note, extra=()):
    verify_static()
    hfile = D / "MATHHARNESS151.json"
    hsha = sha(hfile) if hfile.exists() else None
    with (D / "STAGES151.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(
                    stage=stage,
                    note=note,
                    mathharness_sha=hsha,
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                ),
                ensure_ascii=False,
            )
            + "\n"
        )
    git("add", "--", str(D.relative_to(ROOT)), *extra)
    git("diff", "--cached", "--check")
    git("commit", "-m", f"research(origin151 {stage}): {note[:82]}")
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
        payload = p.read_bytes()
        h = hashlib.sha256(payload).hexdigest()
        q = objects / h
        if not q.exists():
            q.write_bytes(payload)
        assert sha(q) == h
        data[str(p.relative_to(RUN))] = h
    manifest = BACKUP / f"MANIFEST-{stage}.json"
    write(
        manifest,
        dict(
            stage=stage,
            head=head,
            tree=tree,
            base=BASE,
            bundle=bundle.name,
            bundle_sha=sha(bundle),
            data=data,
            mathharness_sha=hsha,
        ),
    )
    git("push", "origin", "HEAD:refs/heads/" + BR)
    assert git("ls-remote", "origin", "refs/heads/" + BR).split()[0] == head
    pub = BACKUP / "PUBLICATION151.jsonl"
    history = (
        [json.loads(x) for x in pub.read_text().splitlines()] if pub.exists() else []
    )
    removed = []
    for z in history:
        b = BACKUP / z["bundle"]
        if not b.exists():
            continue
        assert sha(b) == z["bundle_sha"]
        m = read(BACKUP / z["manifest"])
        assert all(sha(objects / h) == h for h in set(m["data"].values()))
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", z["head"], head],
            cwd=ROOT,
            check=True,
        )
        b.unlink()
        removed.append(b.name)
    result = dict(
        stage=stage,
        head=head,
        tree=tree,
        remote=head,
        bundle=bundle.name,
        bundle_sha=sha(bundle),
        manifest=manifest.name,
        manifest_sha=sha(manifest),
        data_files=len(data),
        mathharness_sha=hsha,
        removed=removed,
    )
    with pub.open("a") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")
    print("CHECKPOINT", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    checkpoint(sys.argv[1], sys.argv[2], sys.argv[3:])
