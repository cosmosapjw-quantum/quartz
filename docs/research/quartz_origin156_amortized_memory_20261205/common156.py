"""Origin156 stage identity, drift watchdog, cumulative publication and verified CAS."""

from pathlib import Path
import os, sys, json, hashlib, subprocess, datetime, shutil, stat

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin156_amortized_memory_run_20261205"
PARENT = ROOT.parent / "quartz_origin155_causal_memory_20261205"
PD = PARENT / "docs/research/quartz_origin155_causal_memory_20261205"
PRUN = ROOT.parent / "quartz_origin155_causal_memory_run_20261205"
BASE = "33dab1ff1a06b162fdb64c5401159fb22ff58026"
BR = "research/quartz-origin156-amortized-memory-20261205"
BACKUP = Path("/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups")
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
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(
        json.dumps(v, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    os.replace(tmp, p)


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
                "QUARTZ154_",
                "QUARTZ156_",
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


def verify_cas_object(objects, digest, verified_objects):
    # The caller supplies a new set for each checkpoint. Only a successful full
    # byte hash adds an immutable CAS object; no prior-stage or metadata trust.
    if digest not in verified_objects:
        assert sha(objects / digest) == digest, ("raw CAS identity lost", digest)
        verified_objects.add(digest)
    return True


def checkpoint(stage, note, extra=()):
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
    for p in (
        "quartz_idea_foundry_skeleton.zip",
        "quartz_idea_foundry_skeleton.patch",
        "src/mcts/state151.rs",
        "src/mcts/memory154.rs",
        "src/games/go.rs",
        "src/games/chess.rs",
    ):
        assert git("hash-object", p) == git("rev-parse", BASE + ":" + p)
    anchors = json.loads((PD / "DRIFT155.jsonl").read_text().splitlines()[-1])[
        "anchors"
    ]
    for a in anchors:
        b = subprocess.check_output(
            ["git", "show", a["commit"] + ":" + a["path"]], cwd=ROOT
        )
        assert hashlib.sha256(b).hexdigest() == a["sha256"]
    frozen = D / "THEORY_FREEZE156.json"
    if frozen.exists():
        for name, digest in read(frozen)["sources"].items():
            assert sha(D / name) == digest, ("frozen theory changed", name)
    design = D / "DESIGN_FREEZE156.json"
    if design.exists():
        for name, digest in read(design)["sources"].items():
            assert sha(D / name) == digest, ("frozen design changed", name)
    allowed = {
        "src/mcts/memory156.rs",
        "src/mcts/memory155.rs",
        "src/mcts/memory153.rs",
        "src/mcts/state152.rs",
        "src/mcts/hetero139_nn.rs",
        "src/mcts/mod.rs",
    }
    assert set(git("diff", "--name-only", BASE, "--", "src").splitlines()) <= allowed, (
        "out-of-scope native change"
    )
    stagefile = D / "STAGES156.jsonl"
    stages = (
        [json.loads(x) for x in stagefile.read_text().splitlines()]
        if stagefile.exists()
        else []
    )
    assert stage not in [x["stage"] for x in stages]
    order = [f"{prefix}{i:02d}" for prefix in ("R", "C") for i in range(1, 11)]
    assert [x["stage"] for x in stages] == order[: len(stages)] and stage == order[
        len(stages)
    ], "stage order mismatch"
    git("add", "--", str(D.relative_to(ROOT)), *extra)
    git("diff", "--cached", "--check")
    with (D / "DRIFT156.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    "stage": stage,
                    "anchors": anchors,
                    "parent_unchanged": True,
                    "protected_assets": True,
                    "goal": "expected root decision loss reduction per full measured compute cost",
                    "scope": "Explicit immutable session model/gate binding, causal pair-correlation controller and protected head updates; ordinary PUCT/rules/default unchanged",
                    "semantic_gate": "stage artifact determines actual claim; phase completion is not improvement evidence",
                }
            )
            + "\n"
        )
    hs = sha(D / "MATHHARNESS156.json")
    with stagefile.open("a") as f:
        f.write(
            json.dumps(
                {
                    "stage": stage,
                    "note": note,
                    "mathharness_sha256": hs,
                    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    git("add", "--", str(D.relative_to(ROOT)), *extra)
    git("diff", "--cached", "--check")
    git("commit", "-m", f"research(origin156 {stage}): {note[:85]}")
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    BACKUP.mkdir(exist_ok=True)
    objects = BACKUP / "objects"
    objects.mkdir(exist_ok=True)
    basefile = BACKUP / "BASE156.json"
    if not basefile.exists():
        basebundle = BACKUP / f"BASE-{BASE[:12]}.bundle"
        git(
            "bundle",
            "create",
            str(basebundle),
            "refs/heads/research/quartz-origin155-causal-memory-20261205",
        )
        subprocess.run(
            ["git", "bundle", "verify", str(basebundle)],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        write(
            basefile,
            {
                "base": BASE,
                "path": str(basebundle),
                "source_ref": "refs/heads/research/quartz-origin155-causal-memory-20261205",
                "sha256": sha(basebundle),
                "bytes": basebundle.stat().st_size,
            },
        )
    bundle = BACKUP / f"{stage}-{head[:12]}.bundle"
    git("bundle", "create", str(bundle), "HEAD", "^" + BASE)
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    data = {}
    data_meta = {}
    verified_objects = set()
    referenced_objects = set()
    source_bytes = 0

    def progress(phase, **details):
        print(
            "CHECKPOINT_PROGRESS",
            json.dumps(
                {
                    "stage": stage,
                    "phase": phase,
                    "data_files": len(data),
                    "source_bytes_processed": source_bytes,
                    "unique_cas_objects_verified": len(verified_objects),
                    **details,
                }
            ),
            flush=True,
        )

    progress("data_started")
    if RUN.exists():
        for p in RUN.rglob("*"):
            if (
                not p.is_file()
                or any(x in p.parts for x in ("target", "__pycache__", ".git"))
                or p.suffix == ".partial"
            ):
                continue
            before = p.stat()
            digest = sha(p)
            q = objects / digest
            if not q.exists():
                assert digest not in verified_objects, (
                    "verified CAS object disappeared",
                    digest,
                )
                old = (
                    Path(
                        "/mnt/extdrive/QuartzResearch/quartz_origin155_causal_memory_backups/objects"
                    )
                    / digest
                )
                if old.is_file():
                    assert sha(old) == digest
                    os.link(old, q)
                else:
                    shutil.copyfile(p, q)
            verify_cas_object(objects, digest, verified_objects)
            referenced_objects.add(digest)
            after = p.stat()
            identity = lambda s: (
                s.st_dev,
                s.st_ino,
                s.st_size,
                s.st_mtime_ns,
                s.st_ctime_ns,
                s.st_mode,
            )
            assert identity(before) == identity(after), (
                "raw input changed during checkpoint",
                str(p),
            )
            rel = str(p.relative_to(RUN))
            data[rel] = digest
            data_meta[rel] = {
                "bytes": after.st_size,
                "mode": stat.S_IMODE(after.st_mode),
                "source_type": "symlink" if p.is_symlink() else "regular_file",
                "symlink_target": os.readlink(p) if p.is_symlink() else None,
                "restore_type": "regular_file_from_verified_bytes",
            }
            source_bytes += after.st_size
            if len(data) % 500 == 0:
                progress("data_in_progress")
    progress("data_complete")
    manifest = BACKUP / f"MANIFEST-{stage}.json"
    base_info = read(basefile)
    restore_tools = {}
    toolroot = BACKUP / "restore_tools" / head[:12]
    toolroot.mkdir(parents=True, exist_ok=True)
    for name in ("common156.py", "restore156.py"):
        source = D / name
        dest = toolroot / name
        digest = sha(source)
        if not dest.exists():
            shutil.copyfile(source, dest)
        assert sha(dest) == digest
        restore_tools[name] = {
            "path": str(dest.relative_to(BACKUP)),
            "sha256": digest,
            "bytes": dest.stat().st_size,
        }
    write(
        manifest,
        {
            "stage": stage,
            "head": head,
            "tree": tree,
            "base": BASE,
            "bundle": bundle.name,
            "bundle_sha": sha(bundle),
            "base_info_sha256": sha(basefile),
            "base_bundle": Path(base_info["path"]).name,
            "base_bundle_sha256": base_info["sha256"],
            "data": data,
            "data_meta": data_meta,
            "data_meta_schema": "origin156_run_file_metadata/v1",
            "restore_tools": restore_tools,
            "mathharness_sha": hs,
        },
    )
    git("push", "origin", "HEAD:refs/heads/" + BR)
    assert git("ls-remote", "origin", "refs/heads/" + BR).split()[0] == head
    pub = BACKUP / "PUBLICATION156.jsonl"
    history = (
        [json.loads(x) for x in pub.read_text().splitlines()] if pub.exists() else []
    )
    removed = []
    for old in history:
        oldpath = BACKUP / old["manifest"]
        assert sha(oldpath) == old["manifest_sha"], (
            "historical manifest identity mismatch",
            old["stage"],
        )
        oldm = read(oldpath)
        old_digests = set(oldm["data"].values())
        referenced_objects.update(old_digests)
        for digest in old_digests:
            verify_cas_object(objects, digest, verified_objects)
        progress(
            "historical_cas_verified",
            historical_stage=old["stage"],
            historical_unique_references=len(old_digests),
        )
        b = BACKUP / old["bundle"]
        if not b.exists():
            continue
        assert sha(b) == old["bundle_sha"]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", old["head"], head],
            cwd=ROOT,
            check=True,
        )
        b.unlink()
        removed.append(b.name)
    assert verified_objects == referenced_objects, (
        "CAS reference union verification incomplete"
    )
    out = {
        "stage": stage,
        "head": head,
        "tree": tree,
        "remote": head,
        "bundle": bundle.name,
        "bundle_sha": sha(bundle),
        "manifest": manifest.name,
        "manifest_sha": sha(manifest),
        "data_files": len(data),
        "mathharness_sha": hs,
        "removed": removed,
        "cas_unique_objects_verified": len(verified_objects),
        "cas_verification_scope": "current and all historical publication manifests; each unique digest fully hashed once in this checkpoint",
    }
    with pub.open("a") as f:
        f.write(json.dumps(out, sort_keys=True) + "\n")
    print("CHECKPOINT", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    checkpoint(sys.argv[1], sys.argv[2], sys.argv[3:])
