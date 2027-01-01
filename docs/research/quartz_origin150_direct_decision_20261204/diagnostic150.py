from checkpoint150 import *
from run150 import env, BIN
import concurrent.futures as cf

P = read(D / "PLAN150.json")
T = read(D / "TRAIN150.json")
F = read(D / "FREEZE150.json")
assert sha(BIN) == F["binary_sha"]


def run(job):
    l, a, b, seed = job
    d = RUN / "models" / l / str(seed)
    target = RUN / "diagnostic_models" / l / str(seed) / (a + "vs" + b)
    target.mkdir(parents=True, exist_ok=False)
    for src, dst in ((b, "B"), (a, "Q")):
        f = d / (src + ".bin")
        assert sha(f) == T["model_hashes"][str(f.relative_to(RUN))]
        shutil.copy2(f, target / (dst + ".bin"))
    stem = f"diagnostic_{a}vs{b}_{l}_{seed}"
    files = {}
    for split in ["arena"] + (
        ["neural"]
        if l in ("tictactoe", "hex5", "gravity_connect4")
        and a in ("DG", "DT", "DX", "H2", "M")
        else []
    ):
        raw = RUN / (stem + "_" + split + ".jsonl")
        log = RUN / (stem + "_" + split + ".stderr.log")
        cmd = [str(BIN), "--hetero150", l, split, str(target)]
        with raw.open("w") as f, log.open("w") as e:
            pr = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=e, timeout=180)
        rows = [json.loads(x) for x in raw.open()]
        assert pr.returncode == 0 and len(rows) == (4 if split == "arena" else 16)
        files[split] = dict(
            raw=raw.name,
            sha=sha(raw),
            stderr=log.name,
            stderr_sha=sha(log),
            rows=len(rows),
            argv=cmd,
        )
        if split == "arena":
            print(
                "DIAG",
                l,
                a,
                b,
                seed,
                [(r["candidate_wdl"], len(r["moves"])) for r in rows],
                flush=True,
            )
    return dict(
        lane=l,
        arm=a,
        reference=b,
        opt=seed,
        files=files,
        models={k: sha(target / (k + ".bin")) for k in ("B", "Q")},
    )


jobs = []
for l in P["lanes"]:
    for a, b in (
        ("DG", "D"),
        ("DT", "DG"),
        ("DX", "K"),
        ("H2", "K"),
        ("M", "K"),
        ("XA", "EA"),
        ("S", "P"),
    ):
        for seed in P["optimizer_seeds"]:
            if (
                T["model_hashes"][f"models/{l}/{seed}/{a}.bin"]
                != T["model_hashes"][f"models/{l}/{seed}/{b}.bin"]
            ):
                jobs.append((l, a, b, seed))
with cf.ThreadPoolExecutor(max_workers=3) as ex:
    out = list(ex.map(run, jobs))
write(
    D / "DIAGNOSTIC150.json",
    dict(
        results=out,
        scope="actual distinct frozen models, reused main game opening families, new actual small-domain MCTS inference for direct candidates; not independent strength promotion",
    ),
)
