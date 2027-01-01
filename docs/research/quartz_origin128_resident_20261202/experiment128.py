from checkpoint128 import *
import random, collections as C

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin127_typed_identity_20261202"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin120_obligation_20261202"))
from math127 import key as exact_key, planes, unpack
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN127 / "mcts_demo127"
NEW = RUN / "mcts_demo128"
MODES = dict(F=0, E=0, C=1, R=2, L=3, A=4)
ARMS = tuple(MODES)
BUDGET = 64


def canonical(h):
    return b.canonical(h[::2], h[1::2])


def plan():
    rng = random.Random(12820261202)
    seen = set()
    sources = {}
    for f in sorted((ROOT / "docs/research").glob("*/OPEN*.json")):
        try:
            q = read(f)
        except (ValueError, OSError):
            continue
        if not isinstance(q, dict):
            continue
        for v in q.get("openings", []):
            if isinstance(v, dict) and len(v.get("moves", [])) == 4:
                seen.add(canonical(v["moves"]))
        sources[str(f.relative_to(ROOT))] = sha(f)
    f = P2D / "heldout_openings.json"
    for q in read(f)["openings"]:
        seen.add(canonical(q["moves"]))
    sources[str(f)] = sha(f)
    for f in sorted((P2 / "results_p2/exit").glob("*selfplay*.jsonl")) + sorted(
        RUN127.glob("arena/*.jsonl")
    ):
        for l in f.open():
            g = json.loads(l)
            h = (
                g["opening"]["moves"].copy()
                if "opening" in g
                else [int(m) for m in g["opening_id"].split("_")[1:]]
            )
            h += [z["best"] for z in g["moves"]]
            if len(h) >= 4 and len(set(h[:4])) == 4:
                seen.add(canonical(h[:4]))
        sources[str(f)] = sha(f)
    initial = len(seen)
    panels = {}
    for split, n in (("dev", 4), ("arena", 10), ("transfer", 4), ("replay", 4)):
        rows = []
        for i in range(n):
            while True:
                h = rng.sample(range(49), 4)
                k = canonical(h)
                if k not in seen:
                    break
            seen.add(k)
            a, c = k
            h = [m for pair in zip(a, c) for m in pair]
            rows.append(
                dict(
                    opening_id="O4_" + "_".join(f"{m:02}" for m in h),
                    moves=h,
                    sha=hashlib.sha256(json.dumps(k).encode()).hexdigest()[:16],
                )
            )
        f = D / ("OPEN_" + split.upper() + "128.json")
        write(f, dict(openings=rows, scope=split))
        panels[split] = dict(path=str(f), sha256=sha(f), n=n)
    models = {"X1": dict(path=str(EV), sha256=sha(EV))}
    for k, v in read(P113 / "TRAINLOCK113.json")["models"].items():
        if k in ("A1_11331", "C3L_11331"):
            assert sha(v["path"]) == v["sha256"]
            models[k] = {a: v[a] for a in ("path", "sha256")}
    write(
        D / "PLAN128.json",
        dict(
            panels=panels,
            models=models,
            prior_positions=initial,
            sources=sources,
            budget=BUDGET,
            modes=MODES,
            dev=[["E", "F"], ["C", "F"], ["R", "C"], ["L", "R"], ["A", "R"]],
            arena=[["E", "F"], ["C", "F"], ["R", "F"], ["L", "R"], ["A", "R"]],
            transfer=[["A", "F"], ["R", "F"]],
            scope="same full history/strict TT/common B64 PUCT+W proof, matched additional visits for F/E/C/R, L/A count credit; no NI",
        ),
    )


def setup(model="X1", binary=None):
    import torch

    torch.set_num_threads(1)
    os.environ.update(
        QUARTZ_DISABLE_NN_CACHE="1",
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_ASYNC_PIPELINE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    m = read(D / "PLAN128.json")["models"][model]
    assert sha(m["path"]) == m["sha256"]
    b.RUST_BINARY = str(binary or NEW)
    b.MODELS[model] = (m["path"], m["sha256"])
