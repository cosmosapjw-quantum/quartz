"""Execution glue: frozen original p2bench, no search or learner changes."""

from common import *
import random, concurrent.futures as cf, traceback

sys.path.insert(0, str(OLD / "scripts/p2"))
os.environ.update(env())
import p2bench as b

b.RUST_BINARY = str(BIN)
E = read(OD / "ENGINES150.json")
for k in ("NN7_41", "NN7_101", "NN7_211", "NN7_X1"):
    z = E["external"][k]
    b.MODELS[k] = (z["path"], z["sha256"])


def openings():
    rng = random.Random(20261204150)
    used = set()
    rows = []
    while len(rows) < 80:
        mv = rng.sample(range(49), 4)
        key = b.canonical(mv[::2], mv[1::2])
        if key in used:
            continue
        used.add(key)
        rows.append(
            dict(
                opening_id="O4_" + "_".join(str(i) for i in mv),
                moves=mv,
                sha=hashlib.sha256(json.dumps(key).encode()).hexdigest(),
                split="train" if len(rows) < 32 else "test",
            )
        )
    return rows


def jobs():
    op = read(D / "OPENINGS.json")["openings"]
    test = op[32:40]
    tr = op[:16]
    out = []
    for model in ("NN7_41", "NN7_101", "NN7_211", "NN7_X1"):
        for cap in (16, 64):
            for ref in ("A1", "PUCT"):
                out.append(
                    dict(
                        id=f"locked_{model}_{cap}_{ref}",
                        model=model,
                        x=f"C3LI_t1@{cap}",
                        y=f"{ref}_t1@{cap}",
                        openings=test,
                        record=False,
                        phase="locked",
                    )
                )
        out.append(
            dict(
                id=f"locked_{model}_cheaper",
                model=model,
                x="C3LI_t1@64",
                y="A1_t1@32",
                openings=test,
                record=False,
                phase="locked",
            )
        )
        out.append(
            dict(
                id=f"locked_{model}_parallel",
                model=model,
                x="C3LI@64",
                y="A1@64",
                openings=test,
                record=False,
                phase="locked",
            )
        )
        out.append(
            dict(
                id=f"null_{model}",
                model=model,
                x="A1_t1@16",
                y="A1_t1@16",
                openings=test[:2],
                record=False,
                phase="null",
            )
        )
    for arm in ("A1", "C3LI"):
        out.append(
            dict(
                id="teacher_" + arm,
                model="NN7_X1",
                x=arm + "_t1@32",
                y=arm + "_t1@32",
                openings=tr,
                record=True,
                phase="teacher",
            )
        )
    return out


def worker(job):
    import torch

    torch.set_num_threads(1)
    b.RECORD_POLICY = job["record"]
    target = RUN / "locked"
    target.mkdir(exist_ok=True)
    raw = target / (job["id"] + ".jsonl")
    receipt = target / (job["id"] + ".receipt.json")
    assert not raw.exists()
    games = [
        (o, c)
        for i, o in enumerate(job["openings"])
        for c in ((True, False) if i % 2 == 0 else (False, True))
    ]
    t = time.monotonic()
    try:
        rows = b.run_block((job["model"], job["x"], job["y"], games))
        with raw.open("w") as f:
            for r in rows:
                r["job"] = job["id"]
                r["phase"] = job["phase"]
                r["model_sha"] = b.MODELS[job["model"]][1]
                r["protocol_failure"] = any(
                    q.get("illegal") or q.get("server_restart") for q in r["moves"]
                )
                f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
        assert len(rows) == len(games)
        out = dict(
            job=job,
            status="COMPLETED",
            games=len(rows),
            protocol_failures=sum(r["protocol_failure"] for r in rows),
            seconds=time.monotonic() - t,
            raw=str(raw.relative_to(RUN)),
            sha=sha(raw),
        )
    except Exception as ex:
        out = dict(
            job=job,
            status="FAILED",
            error=repr(ex),
            traceback=traceback.format_exc(),
            seconds=time.monotonic() - t,
        )
    write(receipt, out)
    print(
        "LOCKED",
        job["id"],
        out["status"],
        out.get("games"),
        round(out["seconds"], 2),
        flush=True,
    )
    return out


def main():
    verify_inputs()
    js = jobs()
    write(D / "LOCKED_JOBS.json", js)
    with cf.ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(worker, js))
    write(
        D / "LOCKED_EXECUTION.json",
        dict(
            results=res,
            planned_games=sum(2 * len(j["openings"]) for j in js),
            source="original p2bench.run_block",
            timing_scope="CPU shared host; no isolated latency claim",
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        write(
            D / "OPENINGS.json",
            dict(
                seed=20261204150,
                openings=openings(),
                scope="Fresh four-ply D4-unique sampled opening sets; benchmark train/test disjoint, no claim against every historical state. Test first8 used locked and distinct subsequent panels reserved for post-training.",
            ),
        )
        write(D / "LOCKED_JOBS.json", jobs())
    else:
        main()
