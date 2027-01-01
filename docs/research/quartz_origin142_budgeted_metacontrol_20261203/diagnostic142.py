from checkpoint142 import *
import os, concurrent.futures as cf

P = read(D / "PLAN142.json")
T = read(D / "TRAIN142.json")
BIN = RUN / "mcts_demo142"
assert sha(BIN) == read(D / "FREEZE142.json")["binary_sha"]
env = os.environ.copy()
for k in list(env):
    if k.startswith(
        (
            "QUARTZ_ORIGIN",
            "QUARTZ_MEMORY",
            "QUARTZ_NO_BUY",
            "QUARTZ142_STOP",
            "QUARTZ141_STOP",
        )
    ):
        env.pop(k)
env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(l, a, s):
    d = RUN / "models" / l / str(s)
    target = RUN / "diagnostic_models" / l / str(s) / a
    target.mkdir(parents=True, exist_ok=False)
    for src, dst in (("K", "K"), (a, "Q")):
        f = d / (src + ".bin")
        assert sha(f) == T["model_hashes"][str(f.relative_to(RUN))]
        shutil.copy2(f, target / (dst + ".bin"))
    stem = f"diagnostic_{a}_{l}_{s}"
    raw = RUN / (stem + ".jsonl")
    log = RUN / (stem + ".stderr.log")
    cmd = [str(BIN), "--hetero142", l, "arena", str(target)]
    with raw.open("w") as f, log.open("w") as e:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=e, timeout=180)
    rr = [json.loads(x) for x in raw.open()]
    assert proc.returncode == 0 and len(rr) == 4
    z = dict(
        lane=l,
        arm=a,
        opt=s,
        raw=raw.name,
        raw_sha=sha(raw),
        stderr=log.name,
        stderr_sha=sha(log),
        models={k: sha(target / (k + ".bin")) for k in ("K", "Q")},
        argv=cmd,
        games=len(rr),
    )
    print(
        "DIAG", l, a, s, [(g["candidate_wdl"], len(g["moves"])) for g in rr], flush=True
    )
    return z


# Explicit post-selection diagnostic; frozen D on all lanes, A25 on exact-changed lanes.
# Never select based on these games, which reuse the sealed arena openings.
jobs = [(l, "D", s) for l in P["lanes"] for s in P["optimizer_seeds"]]
active = [
    l
    for l, z in T["lanes"].items()
    if z["exact_policy_changes"] or z["exact_value_changes"]
]
jobs += [(l, "A25", s) for l in active for s in P["optimizer_seeds"]]
with cf.ThreadPoolExecutor(max_workers=3) as ex:
    fs = [ex.submit(run, *j) for j in jobs]
    out = [f.result() for f in cf.as_completed(fs)]
write(
    D / "DIAGNOSTIC142.json",
    dict(
        results=sorted(out, key=lambda z: (z["lane"], z["arm"], z["opt"])),
        scope="post-selection diagnostics with fixed D and A25, matched K teacher comparator; reused arena openings; no independent strength credit",
    ),
)
