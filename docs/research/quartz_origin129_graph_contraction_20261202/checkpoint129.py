from pathlib import Path
import os, json, sys, hashlib, subprocess, shutil, datetime

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin129_graph_contraction_run_20261202"
BACKUP = (
    Path.home() / "Dropbox/personal_projects/quartz_origin129_graph_contraction_backups"
)
BASE = "774aefd6fd907d99860f3b6e7a86bd322e2c0741"
BR = "research/quartz-origin129-graph-contraction-20261202"
P128 = ROOT / "docs/research/quartz_origin128_resident_20261202"
RUN128 = ROOT.parent / "quartz_origin128_resident_run_20261202"
P127 = (
    ROOT.parent
    / "quartz_origin127_typed_identity_20261202/docs/research/quartz_origin127_typed_identity_20261202"
)
RUN127 = ROOT.parent / "quartz_origin127_typed_identity_run_20261202"
P126 = (
    ROOT.parent
    / "quartz_origin126_history_memory_20261202/docs/research/quartz_origin126_history_memory_20261202"
)
RUN126 = ROOT.parent / "quartz_origin126_history_memory_run_20261202"
P125 = (
    ROOT.parent
    / "quartz_origin125_paid_prefix_20261202/docs/research/quartz_origin125_paid_prefix_20261202"
)
RUN125 = ROOT.parent / "quartz_origin125_paid_prefix_run_20261202"
P124 = (
    ROOT.parent
    / "quartz_origin124_preservation_20261202/docs/research/quartz_origin124_preservation_20261202"
)
RUN124 = ROOT.parent / "quartz_origin124_preservation_run_20261202"
P123 = (
    ROOT.parent
    / "quartz_origin123_dynamic_20261202/docs/research/quartz_origin123_dynamic_20261202"
)
RUN123 = ROOT.parent / "quartz_origin123_dynamic_run_20261202"
P122 = (
    ROOT.parent
    / "quartz_origin122_intervention_20261202/docs/research/quartz_origin122_intervention_20261202"
)
RUN122 = ROOT.parent / "quartz_origin122_intervention_run_20261202"
P121 = (
    ROOT.parent
    / "quartz_origin121_calibration_20261202/docs/research/quartz_origin121_calibration_20261202"
)
RUN121 = ROOT.parent / "quartz_origin121_calibration_run_20261202"
P120 = (
    ROOT.parent
    / "quartz_origin120_obligation_20261202/docs/research/quartz_origin120_obligation_20261202"
)
RUN120 = ROOT.parent / "quartz_origin120_obligation_run_20261202"
P119 = (
    ROOT.parent
    / "quartz_origin119_frontier_20261202/docs/research/quartz_origin119_frontier_20261202"
)
RUN119 = ROOT.parent / "quartz_origin119_frontier_run_20261202"
P118 = (
    ROOT.parent
    / "quartz_origin118_polarity_20261202/docs/research/quartz_origin118_polarity_20261202"
)
RUN118 = ROOT.parent / "quartz_origin118_polarity_run_20261202"
P117 = (
    ROOT.parent
    / "quartz_origin117_proof_choice_20261202/docs/research/quartz_origin117_proof_choice_20261202"
)
RUN117 = ROOT.parent / "quartz_origin117_proof_choice_run_20261202"
P116 = (
    ROOT.parent
    / "quartz_origin116_adaptive_20261202/docs/research/quartz_origin116_adaptive_20261202"
)
RUN116 = ROOT.parent / "quartz_origin116_adaptive_run_20261202"
P115 = (
    ROOT.parent
    / "quartz_origin115_causal_20261202/docs/research/quartz_origin115_causal_20261202"
)
RUN115 = ROOT.parent / "quartz_origin115_causal_run_20261202"
P114 = (
    ROOT.parent
    / "quartz_origin114_reinvest_20261202/docs/research/quartz_origin114_reinvest_20261202"
)
RUN114 = ROOT.parent / "quartz_origin114_reinvest_run_20261202"
P113 = ROOT / "docs/research/quartz_origin113_sibling_20261202"
RUN113 = ROOT.parent / "quartz_origin113_sibling_run_20261202"
P112 = (
    ROOT.parent
    / "quartz_origin112_incremental_20261202/docs/research/quartz_origin112_incremental_20261202"
)
RUN112 = ROOT.parent / "quartz_origin112_incremental_run_20261202"
P111 = (
    ROOT.parent
    / "quartz_origin111_proof_20261202/docs/research/quartz_origin111_proof_20261202"
)
RUN111 = ROOT.parent / "quartz_origin111_proof_run_20261202"
P109 = (
    ROOT.parent
    / "quartz_origin109_paid_20261201/docs/research/quartz_origin109_paid_20261201"
)
P110 = (
    ROOT.parent
    / "quartz_origin110_sequential_20261201/docs/research/quartz_origin110_sequential_20261201"
)
P2 = ROOT.parent / "quartz_p2_native_20261201"
P2D = P2 / "docs/research/quartz_p2_native_20261201"
P108 = (
    ROOT.parent / "quartz_audit104_20261201/docs/research/quartz_origin108_ctg_20261201"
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
    st = D / "STAGES129.jsonl"
    prior = [json.loads(l) for l in st.read_text().splitlines()] if st.exists() else []
    assert stage == [f"{k}{i:02}" for k in "RC" for i in range(1, 11)][len(prior)], (
        stage,
        len(prior),
    )
    for f in files:
        if f.suffix in (".py", ".rs", ".md"):
            t = f.read_text()
            assert all(x == x.rstrip() for x in t.splitlines()), f
    wp = D / "MATHHARNESS129.json"
    w = read(wp)
    assert sum(w["bank"].values()) == 16384
    q = w["seq129_proposal"]
    w.setdefault("seq129_stage_history", []).append(
        dict(
            stage=stage,
            note=note,
            masses=q["masses"].copy(),
            evidence_ids=q["evidence_ids"].copy(),
            prior_sha=sha(wp),
        )
    )
    write(wp, w)
    e = {str(p.relative_to(ROOT)): sha(p) for p in files}
    with st.open("a") as f:
        f.write(
            json.dumps(
                dict(
                    stage=stage,
                    note=note,
                    evidence=e,
                    weights=sha(wp),
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                ),
                sort_keys=True,
            )
            + "\n"
        )
    for p in files + [wp, st]:
        git("add", "--", str(p.relative_to(ROOT)))
    git("diff", "--cached", "--check")
    git("commit", "-m", f"research(origin129 {stage}): {note[:76]}")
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
    # Content-addressed copies retain old versions even when a log grows.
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
    pub = BACKUP / "PUBLICATION129.jsonl"
    old = [json.loads(l) for l in pub.read_text().splitlines()] if pub.exists() else []
    removed = []
    for z in old:
        f = BACKUP / z["bundle"]
        if f.exists():
            assert sha(f) == z["bundle_sha"]
            m = read(BACKUP / z["manifest"])
            assert sha(BACKUP / z["manifest"]) == z["manifest_sha"]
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
    rec = dict(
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
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    print("PUBLISHED129", stage, head, len(data), len(removed), flush=True)


def credit(name, signals, n):
    w = read(D / "MATHHARNESS129.json")
    q = w["seq129_proposal"]
    assert name not in q["evidence_ids"]
    import math

    prior = q["masses"].copy()
    for k, v in signals.items():
        if k in prior:
            q["masses"][k] *= math.exp(max(-1.0, min(1.0, v / 0.1 * n / (n + 8))))
    q["evidence_ids"].append(name)
    q.setdefault("updates", []).append(
        dict(
            evidence=name,
            signals=signals,
            families=n,
            prior=prior,
            rule="clipped family-level proposal credit; not posterior best probability",
        )
    )
    write(D / "MATHHARNESS129.json", w)
