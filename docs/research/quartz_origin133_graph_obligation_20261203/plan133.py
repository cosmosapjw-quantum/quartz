from checkpoint133 import *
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
p2 = ROOT.parent / "quartz_p2_native_20261201/docs/research/quartz_p2_native_20261201"
if p2.exists():
    for p in p2.rglob("*open*.json"):
        try:
            ingest(read(p))
        except (ValueError, TypeError):
            pass
historical = len(seen)
rng = random.Random(13320261203)
panels = {}
for split, n in (("dev", 4), ("arena", 12), ("shadow", 12), ("timing", 6)):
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
model = ROOT.parent / "quartz_p2_native_20261201/results_p2/exit/exit1.pt"
assert sha(model) == "08e179a2aef68675299498f1bb4a1a81bb400a59a4d490727a818bfc421063f0"
write(
    D / "PLAN133.json",
    dict(
        budget=32,
        slots=[4, 12],
        proof_slice=8,
        proof_cap=16,
        panels=panels,
        model=str(model),
        model_sha=sha(model),
        arms={
            "M": 6,
            "S": 11,
            "G": 12,
            "P": 15,
            "Z": 16,
            "C": 17,
            "W": 18,
            "L": 19,
            "D": 20,
        },
        pairs=[
            ["P", "M"],
            ["Z", "S"],
            ["C", "P"],
            ["W", "C"],
            ["L", "W"],
            ["L", "P"],
            ["L", "G"],
        ],
        primary=[["P", "M"], ["Z", "S"], ["C", "P"], ["W", "C"], ["L", "W"]],
        historical_opening_catalogue=historical,
        scope="all modes same frozen X1 and serial B32 loop plus root, extra cap16 logical C/W/L; G inherited cap32 separate comparison; shadow <=48; catalogue exclusion not full training exclusion",
    ),
)
