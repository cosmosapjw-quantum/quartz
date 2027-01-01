from pathlib import Path
import hashlib, json, subprocess, datetime, math, shutil, sys

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
BASE = "561190ad2b0325b8db716d39da7813ca58725728"
BR = "research/quartz-origin138-heterogeneous-metacontrol-20261203"
RUN = ROOT.parent / "quartz_origin138_heterogeneous_metacontrol_run_20261203"
BACKUP = (
    Path.home()
    / "Dropbox/personal_projects/quartz_origin138_heterogeneous_metacontrol_backups"
)
RUN.mkdir(exist_ok=True)
BACKUP.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    Path(p).write_text(json.dumps(v, indent=2, sort_keys=True, allow_nan=False) + "\n")


def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def md(name, s):
    p = D / name
    p.write_text(s.strip() + "\n")
    return p


def commit(stage, note, files):
    assert git("branch", "--show-current") == BR
    st = D / "STAGES138.jsonl"
    old = [json.loads(l) for l in st.read_text().splitlines()] if st.exists() else []
    assert stage == [f"{k}{i:02}" for k in "RC" for i in range(1, 11)][len(old)]
    wp = D / "MATHHARNESS138.json"
    w = read(wp)
    assert sum(w["bank"].values()) == 16384
    e = {str(p.relative_to(ROOT)): sha(p) for p in files}
    w.setdefault("seq138_stage_history", []).append(
        dict(
            stage=stage,
            prior_sha=sha(wp),
            masses=w["seq138_proposal"]["masses"].copy(),
            evidence=e,
            note=note,
        )
    )
    write(wp, w)
    with st.open("a") as f:
        f.write(
            json.dumps(
                dict(stage=stage, evidence=e, weights=sha(wp), note=note),
                sort_keys=True,
            )
            + "\n"
        )
    for p in files + [wp, st]:
        git("add", "--", str(p.relative_to(ROOT)))
    git("diff", "--cached", "--check")
    git("commit", "-m", f"research(origin138 {stage}): {note[:72]}")
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    bundle = BACKUP / f"{stage}-{head[:12]}.bundle"
    git("bundle", "create", str(bundle), "HEAD", "^" + BASE)
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    data = {}
    for f in RUN.rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".partial":
            continue
        h = sha(f)
        dest = BACKUP / "objects" / h
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            shutil.copy2(f, dest)
        assert sha(dest) == h
        data[str(f.relative_to(RUN))] = h
    man = BACKUP / f"MANIFEST-{stage}.json"
    write(
        man,
        dict(
            stage=stage,
            head=head,
            base=BASE,
            tree=tree,
            bundle_sha=sha(bundle),
            data=data,
        ),
    )
    git("push", "origin", "HEAD:refs/heads/" + BR)
    assert git("ls-remote", "origin", "refs/heads/" + BR).split()[0] == head
    pub = BACKUP / "PUBLICATION138.jsonl"
    old = [json.loads(l) for l in pub.read_text().splitlines()] if pub.exists() else []
    removed = []
    for z in old:
        f = BACKUP / z["bundle"]
        if f.exists():
            assert (
                sha(f) == z["bundle_sha"]
                and sha(BACKUP / z["manifest"]) == z["manifest_sha"]
            )
            m = read(BACKUP / z["manifest"])
            assert all(
                sha(BACKUP / "objects" / h) == h for h in set(m["data"].values())
            )
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", z["head"], head],
                cwd=ROOT,
                check=True,
            )
            f.unlink()
            removed.append(f.name)
    with pub.open("a") as f:
        f.write(
            json.dumps(
                dict(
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
                ),
                sort_keys=True,
            )
            + "\n"
        )
    print("PUBLISHED138", stage, head, len(data), len(removed), flush=True)
