from checkpoint134 import *
import random

sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b

seen = set()


def ingest(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if (
                k in ("moves", "start", "history")
                and isinstance(v, list)
                and len(v) == 4
                and all(isinstance(t, int) and 0 <= t < 49 for t in v)
                and len(set(v)) == 4
            ):
                seen.add(b.canonical(v[::2], v[1::2]))
            elif k in (
                "openings",
                "panels",
                "dev",
                "arena",
                "timing",
                "transfer",
                "train",
                "calibration",
                "heldout",
                "shadow",
            ):
                ingest(v)
    elif isinstance(x, list):
        for v in x:
            ingest(v)


for p in (ROOT / "docs/research").glob("*/*.json"):
    if p.name.startswith(("OPEN", "PLAN")):
        try:
            ingest(read(p))
        except (ValueError, TypeError):
            pass
historical = len(seen)
rng = random.Random(13420261203)
panels = {}
for split, n in (("dev", 3), ("arena", 8), ("timing", 6)):
    rows = []
    for _ in range(n):
        while True:
            h = rng.sample(range(49), 4)
            k = b.canonical(h[::2], h[1::2])
            if k not in seen:
                break
        seen.add(k)
        h = [m for z in zip(*k) for m in z]
        rows.append(dict(opening_id="O4_" + "_".join(map(str, h)), moves=h))
    panels[split] = rows
old = read(
    ROOT / "docs/research/quartz_origin133_graph_obligation_20261203/PLAN133.json"
)
model = Path(old["model"])
assert sha(model) == old["model_sha"]
write(
    D / "PLAN134.json",
    dict(
        budget=32,
        slots=[4, 12],
        proof_cap=16,
        panels=panels,
        model=str(model),
        model_sha=sha(model),
        modes={"B": "", "W": "W", "H": "H", "WH": "WH"},
        historical_opening_catalogue=historical,
        scope="independent opening catalogue exclusion only; same evaluator, mode18, no training or P2 evidence; cap plus root",
    ),
)
commit(
    "C01",
    "Freeze evaluator, matched common prefixes and prospective families",
    [
        D / "PLAN134.json",
        D / "plan134.py",
        md(
            "C01.md",
            "Use W133 as semantic control B, W/H/WH separate opt-in mutations. Same physical rows and empirical visits, budget B16/32/64 plus root, proof logical cap16. New family panels in PLAN134.json; not full training exclusion. No strength or P2 claim from parity.",
        ),
    ],
)
commit(
    "C02",
    "Map implementation and original independent replay",
    [
        md(
            "C02.md",
            "proof130.rs register, propagate, refine132 and run130; proof130_graph133.rs seed133, need133, path133, plan133, purchase133; proof111.rs Frontier119::query. Existing independent Python reference133.py reproduces eager seed and obligation plan. Preserve strict history neural identity and graph facts; new global index count is not eager target-filtered count.",
        )
    ],
)
commit(
    "C03",
    "Lock numerical and cost contracts",
    [
        md(
            "C03.md",
            "Index join exact/direct precedence, all observations validated against legal colored masks. H cached recurrence invalidation before any subsequent query, include topology without changed bounds. Tests include alias and shared DAG. Count logical/fresh separately; equal actual NN, moves, visits, path, result and trace. Full request CPU and wall plus planner/probe times; no timing recredit. Cost measurements descriptive.",
        )
    ],
)
