#!/usr/bin/env python3
"""Origin151 NN7: frozen openings, actual teachers, six fits and 160 matches."""

from common151 import *
import argparse, concurrent.futures as cf, copy, random, traceback, time
from collections import Counter

os.environ.update(env())
sys.path.insert(0, str(ROOT / "scripts/p2"))
import numpy as np
from learning151 import nn7_orbit_key

OUT = RUN / "nn7"
SEEDS = (1516101, 1516103)
ARMS = {
    "A1_rows": ("A1", "rows"),
    "C3LI_rows": ("C3LI", "rows"),
    "C3LI_balanced": ("C3LI", "balanced"),
}


def save(p, z):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(json.dumps(z, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, p)


def rawrows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def openings():
    used = set()
    old = read(BD / "OPENINGS.json")["openings"]
    for o in old:
        board = [0] * 49
        for i, a in enumerate(o["moves"]):
            board[a] = 1 if i % 2 == 0 else -1
        used.add(nn7_orbit_key(board, 1))
    rng = random.Random(1516000)
    out = []
    while len(out) < 48:
        moves = rng.sample(range(49), 4)
        board = [0] * 49
        for i, a in enumerate(moves):
            board[a] = 1 if i % 2 == 0 else -1
        key = nn7_orbit_key(board, 1)
        if key in used:
            continue
        used.add(key)
        i = len(out)
        out.append(
            dict(
                opening_id="O4_" + "_".join(map(str, moves)),
                moves=moves,
                split="train" if i < 32 else "validation" if i < 40 else "play",
                orbit_sha=hashlib.sha256(repr(key).encode()).hexdigest(),
            )
        )
    return out


def prepare():
    verify_static()
    OUT.mkdir(parents=True, exist_ok=True)
    x1 = read(OD / "ENGINES150.json")["external"]["NN7_X1"]
    assert sha(x1["path"]) == x1["sha256"]
    p = dict(
        schema="quartz_origin151_nn7_v1",
        seeds=list(SEEDS),
        arms=ARMS,
        openings=openings(),
        opening_seed=1516000,
        teacher=x1,
        teacher_binary=str(OLD_BIN),
        teacher_binary_sha=sha(OLD_BIN),
        teacher_cap=32,
        teacher_games=80,
        fits=6,
        steps=48,
        batch=64,
        lr=0.001,
        threads_per_worker=1,
        workers_max=2,
        learning_games=64,
        controller_games=96,
        post_cap=64,
        post_binary=str(RUN / "mcts_demo151"),
        fit_selection="fixed final update; no outcome/validation model choice",
        validation="opening-family disjoint before augmentation; overlapping fitting state orbits excluded",
        sampler_comparison="training BN changes with composition; no gradient identity claim",
    )
    target = OUT / "PLAN.json"
    if target.exists():
        assert read(target) == json.loads(json.dumps(p)), "NN7 plan changed"
    else:
        save(target, p)
    return p


def configure_p2(binary, model):
    import torch

    torch.set_num_threads(1)
    import p2bench as b

    b.RUST_BINARY = str(binary)
    for name, z in model.items():
        b.MODELS[name] = (z["path"], z["sha256"])
    return b


def aggregate_cost(moves):
    return {
        side: dict(
            moves=sum(m["side"] == side for m in moves),
            **{
                key: sum(float(m.get(key) or 0) for m in moves if m["side"] == side)
                for key in ("rows", "ec", "nb", "wall_ms", "srv_cpu_ms", "py_cpu_ms")
            },
        )
        for side in ("X", "Y")
    }


def teacher_job(job):
    teacher, split = job
    p = read(OUT / "PLAN.json")
    target = OUT / f"teacher_{teacher}_{split}.jsonl"
    ops = [o for o in p["openings"] if o["split"] == split]
    existing = rawrows(target) if target.exists() else []
    assert [r["opening_id"] for r in existing] == [
        o["opening_id"] for o in ops[: len(existing)]
    ]
    assert all(r["teacher_model_sha"] == p["teacher"]["sha256"] for r in existing)
    if len(existing) == len(ops):
        return dict(teacher=teacher, split=split, games=len(existing), sha=sha(target))
    b = configure_p2(p["teacher_binary"], {"X1": p["teacher"]})
    b.RECORD_POLICY = True
    spec = teacher + "_t1@32"
    sides = {k: b.Side(spec, "X1") for k in ("X", "Y")}
    t = time.perf_counter()
    try:
        with target.open("a") as f:
            for opening in ops[len(existing) :]:
                score, moves = b.play(sides, opening, True)
                row = dict(
                    teacher=teacher,
                    opening_id=opening["opening_id"],
                    opening_moves=opening["moves"],
                    split=split,
                    x_black=True,
                    x_score=score,
                    x=spec,
                    y=spec,
                    teacher_model_sha=p["teacher"]["sha256"],
                    binary_sha=p["teacher_binary_sha"],
                    runner_sha=sha(__file__),
                    plan_sha=sha(OUT / "PLAN.json"),
                    x_manifest=sides["X"].manifest_hash,
                    y_manifest=sides["Y"].manifest_hash,
                    moves=moves,
                    agg=aggregate_cost(moves),
                    protocol_failure=any(
                        m.get("illegal") or m.get("server_restart") for m in moves
                    ),
                )
                f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                f.flush()
                if row["protocol_failure"]:
                    raise RuntimeError("NN7 teacher protocol failure preserved")
                print(
                    "NN7_TEACHER",
                    teacher,
                    split,
                    opening["opening_id"],
                    len(moves),
                    flush=True,
                )
    finally:
        for side in sides.values():
            side.close()
    return dict(
        teacher=teacher,
        split=split,
        games=len(ops),
        sha=sha(target),
        seconds=time.perf_counter() - t,
    )


def teachers():
    p = prepare()
    assert sha(p["teacher_binary"]) == p["teacher_binary_sha"]
    jobs = [(a, s) for a in ("A1", "C3LI") for s in ("train", "validation")]
    with cf.ProcessPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(teacher_job, jobs))
    save(
        OUT / "TEACHERS.json",
        dict(
            results=receipts,
            planned_games=80,
            actual_games=sum(r["games"] for r in receipts),
        ),
    )
    return receipts


def matched_inputs():
    groups = {a: rawrows(OUT / f"teacher_{a}_train.jsonl") for a in ("A1", "C3LI")}
    assert len(groups["A1"]) == len(groups["C3LI"]) == 32
    counts = []
    for i in range(32):
        assert groups["A1"][i]["opening_id"] == groups["C3LI"][i]["opening_id"]
        count = min(
            sum(bool(r.get("pi")) for r in groups[a][i]["moves"]) for a in groups
        )
        assert count > 0
        counts.append(count)
        for a in groups:
            seen = 0
            for r in groups[a][i]["moves"]:
                if r.get("pi"):
                    seen += 1
                    if seen > count:
                        r.pop("pi")
    files = {}
    for a, rows in groups.items():
        target = OUT / f"matched_{a}_train.jsonl"
        payload = "".join(
            json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows
        )
        if target.exists():
            assert target.read_text() == payload
        else:
            tmp = target.with_name(target.name + ".partial")
            tmp.write_text(payload)
            os.replace(tmp, target)
        files[a] = dict(path=str(target), sha=sha(target))
    receipt = dict(
        files=files,
        positions_per_opening=counts,
        total_positions=sum(counts),
        source={a: sha(OUT / f"teacher_{a}_train.jsonl") for a in groups},
        rule="Per paired opening retain first min(n_A1,n_C3LI) recorded policies; preserve every move for terminal replay; availability-only matching.",
    )
    save(OUT / "TRAIN_INPUTS.json", receipt)
    return receipt


def fit_job(job):
    arm, seed = job
    teacher, sampler = ARMS[arm]
    target = OUT / f"{arm}_{seed}.pt"
    receipt = target.with_suffix(".fit.json")
    if receipt.exists():
        z = read(receipt)
        assert sha(target) == z["sha256"]
        assert z["provenance"]["steps"] == 48 and z["provenance"]["seed"] == seed
        return dict(
            arm=arm,
            seed=seed,
            path=str(target),
            sha256=sha(target),
            fit_receipt=str(receipt),
        )
    if target.exists():
        raise RuntimeError("model exists without fit receipt")
    command = [
        str(PY),
        str(ROOT / "scripts/p2/exit_train.py"),
        str(OUT / f"matched_{teacher}_train.jsonl"),
        "--validation-files",
        str(OUT / f"teacher_{teacher}_validation.jsonl"),
        "--out",
        str(target),
        "--steps",
        "48",
        "--batch",
        "64",
        "--lr",
        "0.001",
        "--seed",
        str(seed),
        "--threads",
        "1",
        "--sampler",
        sampler,
        "--data-seed",
        "1516000",
    ]
    log = OUT / f"train_{arm}_{seed}.log"
    start = time.perf_counter()
    with log.open("x") as f:
        p = subprocess.run(
            command,
            cwd=ROOT,
            env=env(),
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
    execution = dict(
        arm=arm,
        seed=seed,
        argv=command,
        returncode=p.returncode,
        seconds=time.perf_counter() - start,
        runner_sha=sha(__file__),
        plan_sha=sha(OUT / "PLAN.json"),
        log=str(log),
        log_sha=sha(log),
    )
    save(OUT / f"EXEC_FIT_{arm}_{seed}.json", execution)
    assert p.returncode == 0, execution
    z = read(receipt)
    assert (
        z["provenance"]["steps"] == 48 and z["provenance"]["training_examples"] == 3072
    )
    print("NN7_FIT", arm, seed, round(execution["seconds"], 3), flush=True)
    return dict(
        arm=arm,
        seed=seed,
        path=str(target),
        sha256=sha(target),
        fit_receipt=str(receipt),
    )


def fits():
    prepare()
    matched_inputs()
    with cf.ProcessPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(fit_job, [(a, s) for a in ARMS for s in SEEDS]))
    for seed in SEEDS:
        hashes = {
            read(r["fit_receipt"])["provenance"]["init_state_sha"]
            for r in result
            if r["seed"] == seed
        }
        assert len(hashes) == 1, "NN7 initialization mismatch"
    save(OUT / "FITS.json", dict(results=result, actual_fits=6))
    return result


def play_jobs(models):
    p = read(OUT / "PLAN.json")
    ops = [o for o in p["openings"] if o["split"] == "play"]
    jobs = []
    for seed in SEEDS:
        for tag, x, y in (
            ("teacher", f"C3LI_rows_{seed}", f"A1_rows_{seed}"),
            ("sampler", f"C3LI_balanced_{seed}", f"C3LI_rows_{seed}"),
        ):
            jobs.append(
                dict(
                    id=f"learning_{tag}_{seed}",
                    contrast=tag,
                    x="A1_t1@64",
                    y="A1_t1@64",
                    xm=x,
                    ym=y,
                    openings=ops,
                )
            )
    for name in models:
        jobs.append(
            dict(
                id="controller_" + name,
                contrast="controller",
                x="C3LI_t1@64",
                y="A1_t1@64",
                xm=name,
                ym=name,
                openings=ops,
            )
        )
    return jobs


def play_job(job):
    binary = RUN / "mcts_demo151"
    modelrows = read(OUT / "FITS.json")["results"]
    models = {f"{r['arm']}_{r['seed']}": r for r in modelrows}
    b = configure_p2(binary, models)
    b.RECORD_POLICY = False
    target = OUT / (job["id"] + ".jsonl")
    existing = rawrows(target) if target.exists() else []
    pairs = [(o, color) for o in job["openings"] for color in (True, False)]
    assert [(r["opening_id"], r["x_black"]) for r in existing] == [
        (o["opening_id"], c) for o, c in pairs[: len(existing)]
    ]
    hashes = {k: models[job[k]]["sha256"] for k in ("xm", "ym")}
    assert all(
        r["model_hashes"] == hashes and r["binary_sha"] == sha(binary) for r in existing
    )
    if len(existing) == len(pairs):
        return dict(id=job["id"], games=len(existing), sha=sha(target))
    for k in ("xm", "ym"):
        assert sha(models[job[k]]["path"]) == hashes[k]
    sides = {"X": b.Side(job["x"], job["xm"]), "Y": b.Side(job["y"], job["ym"])}
    start = time.perf_counter()
    try:
        with target.open("a") as f:
            for o, color in pairs[len(existing) :]:
                score, moves = b.play(sides, o, color)
                row = dict(
                    job=job["id"],
                    contrast=job["contrast"],
                    opening_id=o["opening_id"],
                    x_black=color,
                    x=job["x"],
                    y=job["y"],
                    xm=job["xm"],
                    ym=job["ym"],
                    model_hashes=hashes,
                    binary_sha=sha(binary),
                    x_score=score,
                    moves=moves,
                    agg=aggregate_cost(moves),
                    runner_sha=sha(__file__),
                    plan_sha=sha(OUT / "PLAN.json"),
                    protocol_failure=any(
                        m.get("illegal") or m.get("server_restart") for m in moves
                    ),
                )
                f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                f.flush()
                if row["protocol_failure"]:
                    raise RuntimeError("NN7 post-play protocol failure preserved")
    finally:
        for s in sides.values():
            s.close()
    rows = rawrows(target)
    receipt = dict(
        id=job["id"],
        contrast=job["contrast"],
        games=len(rows),
        sha=sha(target),
        seconds=time.perf_counter() - start,
        score=sum(r["x_score"] for r in rows) / len(rows),
        wins=sum(r["x_score"] == 1 for r in rows),
        draws=sum(r["x_score"] == 0.5 for r in rows),
        losses=sum(r["x_score"] == 0 for r in rows),
        paired_openings=len(job["openings"]),
    )
    save(OUT / (job["id"] + ".receipt.json"), receipt)
    print(
        "NN7_PLAY",
        job["id"],
        receipt["wins"],
        receipt["draws"],
        receipt["losses"],
        flush=True,
    )
    return receipt


def plays():
    models = {f"{r['arm']}_{r['seed']}": r for r in read(OUT / "FITS.json")["results"]}
    jobs = play_jobs(models)
    save(OUT / "POST_JOBS.json", jobs)
    with cf.ProcessPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(play_job, jobs))
    assert sum(r["games"] for r in result) == 160
    save(
        OUT / "POST_RESULTS.json",
        dict(
            results=result,
            games=160,
            learning_games=64,
            controller_games=96,
            inference="eight shared paired opening clusters; two optimizer seeds; no iid160-game claim",
        ),
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prepare", "teachers", "fits", "play", "all"))
    a = ap.parse_args()
    prepare()
    if a.phase in ("teachers", "all"):
        teachers()
    if a.phase in ("fits", "all"):
        fits()
    if a.phase in ("play", "all"):
        plays()
    verify_static()
    print("NN7_PHASE_COMPLETED", a.phase, flush=True)


if __name__ == "__main__":
    main()
