from checkpoint129 import *
import random, collections as C

sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin127_typed_identity_20261202"))
sys.path.insert(0, str(ROOT / "docs/research/quartz_origin120_obligation_20261202"))
from math127 import key as exact_key, planes, unpack
import p2bench as b

PY = ROOT.parent / "quartz_p2_env_20261201/bin/python"
EV = P2 / "results_p2/exit/exit1.pt"
OLD = RUN128 / "mcts_demo128"
NEW = RUN / "mcts_demo129"
MODES = dict(F=0, E=0, D=0, T=0, R=2, U=2)
CONTRACT = dict(F=0, E=0, D=1, T=2, R=0, U=2)
CACHE = set("EDT")
ARMS = tuple(MODES)
BUDGET = 64


def canonical(h):
    return b.canonical(h[::2], h[1::2])


def plan():
    rng = random.Random(12920261202)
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
    for f in (
        sorted((P2 / "results_p2/exit").glob("*selfplay*.jsonl"))
        + sorted(RUN127.glob("arena/*.jsonl"))
        + sorted(RUN128.glob("arena/*.jsonl"))
        + sorted(RUN128.glob("dev/*.jsonl"))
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
    for split, n in (("dev", 4), ("arena", 8), ("transfer", 4), ("timing", 6)):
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
        f = D / ("OPEN_" + split.upper() + "129.json")
        write(f, dict(openings=rows, scope=split))
        panels[split] = dict(path=str(f), sha256=sha(f), n=n)
    models = {"X1": dict(path=str(EV), sha256=sha(EV))}
    for k, v in read(P128 / "TRAIN128.json")["models"].items():
        assert sha(v["path"]) == v["sha256"]
        models[k + "128"] = {a: v[a] for a in ("path", "sha256")}
    write(
        D / "PLAN129.json",
        dict(
            panels=panels,
            models=models,
            prior_positions=initial,
            sources=sources,
            budget=BUDGET,
            modes=MODES,
            contract=CONTRACT,
            dev=[["D", "E"], ["T", "D"], ["U", "R"]],
            arena=[["D", "E"], ["T", "D"], ["U", "R"], ["T", "F"]],
            transfer=[["T", "E"]],
            scope="exact implementation aliases, same full history/strict TT/common B64 resident+W proof; new weak paired models separate, timing B64/B128",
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
    m = read(D / "PLAN129.json")["models"][model]
    assert sha(m["path"]) == m["sha256"]
    b.RUST_BINARY = str(binary or NEW)
    b.MODELS[model] = (m["path"], m["sha256"])
