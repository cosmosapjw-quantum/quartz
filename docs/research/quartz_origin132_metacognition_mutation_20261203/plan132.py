from checkpoint132 import *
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
rng = random.Random(13220261203)
panels = {}
for split, n in (("train", 28), ("calibration", 16), ("arena", 20), ("timing", 8)):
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
    D / "PLAN132.json",
    dict(
        budget=32,
        probe_at=4,
        proof_slice=16,
        proof_price=1 / 64,
        min_families=4,
        min_branch_families=2,
        panels=panels,
        model=str(model),
        model_sha=sha(model),
        arms={"M": 6, "D": 10, "S": 11, "G": 12, "T": 13, "F": 14},
        pairs=[["S", "M"], ["G", "S"], ["T", "G"], ["F", "S"], ["T", "S"]],
        historical_opening_catalogue=historical,
        scope="M131 comparator, shadow D uses S semantics, family-separated train/calibration/arena/timing, 16 queries each, online cap32, shadow cap64; not full training exclusion",
    ),
)
