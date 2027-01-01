from checkpoint143 import *
import os, concurrent.futures as cf

P = read(D / "PLAN143.json")
T = read(D / "TRAIN143.json")
BIN = RUN / "mcts_demo143"
assert sha(BIN) == read(D / "FREEZE143.json")["binary_sha"]
env = os.environ.copy()
for k in list(env):
    if k.startswith(
        (
            "QUARTZ_ORIGIN",
            "QUARTZ_MEMORY",
            "QUARTZ_NO_BUY",
            "QUARTZ143_RISK",
            "QUARTZ142_STOP",
            "QUARTZ141_STOP",
        )
    ):
        env.pop(k)
env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(l, a, b, s):
    d = RUN / "models" / l / str(s)
    target = RUN / "diagnostic_models" / l / str(s) / (a + "vs" + b)
    target.mkdir(parents=True, exist_ok=False)
    for src, dst in ((b, "B"), (a, "Q")):
        f = d / (src + ".bin")
        assert sha(f) == T["model_hashes"][str(f.relative_to(RUN))]
        shutil.copy2(f, target / (dst + ".bin"))
    stem = f"diagnostic_{a}vs{b}_{l}_{s}"
    raw = RUN / (stem + ".jsonl")
    log = RUN / (stem + ".stderr.log")
    cmd = [str(BIN), "--hetero143", l, "arena", str(target)]
    with raw.open("w") as f, log.open("w") as e:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=e, timeout=180)
    rr = [json.loads(x) for x in raw.open()]
    assert proc.returncode == 0 and len(rr) == 4
    z = dict(
        lane=l,
        arm=a,
        reference=b,
        opt=s,
        raw=raw.name,
        raw_sha=sha(raw),
        stderr=log.name,
        stderr_sha=sha(log),
        models={k: sha(target / (k + ".bin")) for k in ("B", "Q")},
        argv=cmd,
        games=len(rr),
    )
    print(
        "DIAG",
        l,
        a,
        b,
        s,
        [(g["candidate_wdl"], len(g["moves"])) for g in rr],
        flush=True,
    )
    return z


jobs = []
for l in P["lanes"]:
    for a, b in (("T", "B"), ("OC", "B"), ("OC", "T")):
        # Fixed candidates, only actual distinct checkpoint content. OC/T restricted to changed OC.
        if a == "OC" and not any(
            T["model_hashes"][f"models/{l}/{s}/OC.bin"]
            != T["model_hashes"][f"models/{l}/{s}/B.bin"]
            for s in P["optimizer_seeds"]
        ):
            continue
        for s in P["optimizer_seeds"]:
            if (
                T["model_hashes"][f"models/{l}/{s}/{a}.bin"]
                != T["model_hashes"][f"models/{l}/{s}/{b}.bin"]
            ):
                jobs.append((l, a, b, s))
with cf.ThreadPoolExecutor(max_workers=3) as ex:
    fs = [ex.submit(run, *j) for j in jobs]
    out = [f.result() for f in cf.as_completed(fs)]
write(
    D / "DIAGNOSTIC143.json",
    dict(
        results=sorted(
            out, key=lambda z: (z["lane"], z["arm"], z["reference"], z["opt"])
        ),
        scope="fixed post-selection diagnostic, reused arena opening families; actual distinct checkpoints only, no strength credit",
    ),
)
