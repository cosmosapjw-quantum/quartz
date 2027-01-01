from checkpoint130 import *
import random

sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b

seen = set()
for p in (ROOT / "docs/research").glob("*/OPEN*.json"):
    try:
        for x in read(p).get("openings", []):
            if len(x.get("moves", [])) == 4:
                h = x["moves"]
                seen.add(b.canonical(h[::2], h[1::2]))
    except (ValueError, AttributeError):
        pass
rng = random.Random(13020261202)
panels = {}
for split, n in (("dev", 3), ("arena", 6), ("timing", 4)):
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
    D / "PLAN130.json",
    dict(
        budget=32,
        visit_multiplier=4,
        panels=panels,
        model=str(model),
        model_sha=sha(model),
        arms={"B": 3, "P": 4, "Q": 5},
        pairs=[["P", "B"], ["Q", "B"]],
        cache=False,
        scope="fixed cap, fresh strict history graph, same root certificate, no post-search proof; dev and arena separated; exploratory, no P2",
    ),
)
