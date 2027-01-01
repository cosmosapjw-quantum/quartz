"""Original NN7 trainer and p2 match methods; benchmark data/dispatch only."""

from common import *
import concurrent.futures as cf, copy, traceback

sys.path.insert(0, str(OLD / "scripts/p2"))
os.environ.update(env())
import p2bench as b

b.RUST_BINARY = str(BIN)
b.RECORD_POLICY = False
OUT = RUN / "nn7"
OUT.mkdir(exist_ok=True)


def prepare():
    sources = {}
    groups = {}
    for a in ("A1", "C3LI"):
        p = RUN / "locked" / ("teacher_" + a + ".jsonl")
        groups[a] = [json.loads(x) for x in p.read_text().splitlines()]
        assert len(groups[a]) == 32 and all(
            not x["protocol_failure"] for x in groups[a]
        )
        sources[a] = dict(path=str(p), sha=sha(p))
    assert [(g["opening_id"], g["x_black"]) for g in groups["A1"]] == [
        (g["opening_id"], g["x_black"]) for g in groups["C3LI"]
    ]
    counts = []
    for i in range(32):
        k = min(sum(bool(r.get("pi")) for r in groups[a][i]["moves"]) for a in groups)
        assert k > 0
        counts.append(k)
        for a in groups:
            seen = 0
            for r in groups[a][i]["moves"]:
                if r.get("pi"):
                    seen += 1
                    if seen > k:
                        r.pop("pi", None)
    for a in groups:
        p = OUT / ("matched_teacher_" + a + ".jsonl")
        with p.open("x") as f:
            for g in groups[a]:
                f.write(json.dumps(g, sort_keys=True, allow_nan=False) + "\n")
    write(
        OUT / "TRAIN_INPUTS.json",
        dict(
            original=sources,
            matched_positions_per_game=counts,
            total_positions=sum(counts),
            rule="For each prepaired teacher game retain first min(n_A1,n_C3LI) policy examples; preserve all moves for original loader replay. Equal number examples and optimizer batches; different state distributions/targets remain pipeline comparison.",
            files={
                a: dict(
                    path=str(OUT / ("matched_teacher_" + a + ".jsonl")),
                    sha=sha(OUT / ("matched_teacher_" + a + ".jsonl")),
                )
                for a in groups
            },
        ),
    )


def fit(job):
    a, seed = job
    p = OUT / f"{a}_{seed}.pt"
    log = OUT / f"train_{a}_{seed}.log"
    cmd = [
        str(PY),
        str(OLD / "scripts/p2/exit_train.py"),
        str(OUT / ("matched_teacher_" + a + ".jsonl")),
        "--out",
        str(p),
        "--epochs",
        "8",
        "--batch",
        "256",
        "--lr",
        "0.001",
        "--seed",
        str(seed),
        "--threads",
        "1",
    ]
    t = time.monotonic()
    with log.open("x") as f:
        r = subprocess.run(
            cmd, cwd=OLD, env=env(), stdout=f, stderr=subprocess.STDOUT, timeout=900
        )
    out = dict(
        arm=a,
        seed=seed,
        argv=cmd,
        exit=r.returncode,
        seconds=time.monotonic() - t,
        log=str(log.relative_to(RUN)),
        log_sha=sha(log),
        model=str(p),
        model_sha=sha(p) if p.exists() else None,
    )
    write(OUT / f"FIT_{a}_{seed}.json", out)
    assert r.returncode == 0, out
    print("NN7_FIT", a, seed, round(out["seconds"], 2), flush=True)
    return out


def match(job):
    import torch

    torch.set_num_threads(1)
    b.RECORD_POLICY = False
    for k, z in job["models"].items():
        b.MODELS[k] = (z["path"], z["sha"])
    sides = {"X": b.Side(job["x"], job["xm"]), "Y": b.Side(job["y"], job["ym"])}
    raw = OUT / (job["id"] + ".jsonl")
    rows = []
    t = time.monotonic()
    try:
        with raw.open("x") as f:
            for i, o in enumerate(job["openings"]):
                for color in (True, False) if i % 2 == 0 else (False, True):
                    score, moves = b.play(sides, o, color)
                    agg = {}
                    for side in ("X", "Y"):
                        ms = [m for m in moves if m["side"] == side]
                        agg[side] = {
                            k: sum(float(m.get(k) or 0) for m in ms)
                            for k in (
                                "rows",
                                "ec",
                                "wall_ms",
                                "srv_cpu_ms",
                                "py_cpu_ms",
                            )
                        }
                        agg[side]["moves"] = len(ms)
                    row = dict(
                        job=job["id"],
                        x=job["x"],
                        y=job["y"],
                        xm=job["xm"],
                        ym=job["ym"],
                        model_hashes=job["models"],
                        x_manifest=sides["X"].manifest_hash,
                        y_manifest=sides["Y"].manifest_hash,
                        opening_id=o["opening_id"],
                        x_black=color,
                        x_score=score,
                        moves=moves,
                        agg=agg,
                        protocol_failure=any(
                            m.get("illegal") or m.get("server_restart") for m in moves
                        ),
                    )
                    f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    f.flush()
                    rows.append(row)
    finally:
        for s in sides.values():
            s.close()
    out = dict(
        job=job,
        status="COMPLETED",
        games=len(rows),
        protocol_failures=sum(r["protocol_failure"] for r in rows),
        seconds=time.monotonic() - t,
        raw=str(raw.relative_to(RUN)),
        sha=sha(raw),
    )
    write(OUT / (job["id"] + ".receipt.json"), out)
    print("NN7_MATCH", job["id"], len(rows), round(out["seconds"], 2), flush=True)
    return out


def main():
    verify_inputs()
    prepare()
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        fits = list(
            ex.map(fit, [(a, s) for a in ("A1", "C3LI") for s in (15171, 15181)])
        )
    models = {
        f"{r['arm']}_{r['seed']}": dict(path=r["model"], sha=r["model_sha"])
        for r in fits
    }
    write(
        D / "NN7_FITS.json",
        dict(
            fits=fits,
            scope="existing trainer actual4 fits; matched example/update budget; internal random validation after symmetry augmentation not generalization evidence",
        ),
    )
    ops = read(D / "OPENINGS.json")["openings"][40:48]
    jobs = []
    for model in models:
        for ref in ("A1", "PUCT"):
            jobs.append(
                dict(
                    id=f"same_{model}_{ref}",
                    x="C3LI_t1@64",
                    y=ref + "_t1@64",
                    xm=model,
                    ym=model,
                    models=models,
                    openings=ops,
                )
            )
    for seed in (15171, 15181):
        for contrast, arm in (("learning", "A1"), ("combined", "C3LI")):
            jobs.append(
                dict(
                    id=f"{contrast}_{seed}",
                    x=arm + "_t1@64",
                    y="A1_t1@64",
                    xm=f"C3LI_{seed}",
                    ym=f"A1_{seed}",
                    models=models,
                    openings=ops,
                )
            )
    write(D / "NN7_JOBS.json", jobs)
    with cf.ProcessPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(match, jobs))
    write(
        D / "NN7_EXECUTION.json",
        dict(
            results=results,
            planned_games=192,
            fits=4,
            scope="Fresh benchmark-disjoint opening panel; same evaluator search effect and same A1 learning effect separate. Combined secondary only.",
        ),
    )


if __name__ == "__main__":
    main()
