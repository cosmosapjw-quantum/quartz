from checkpoint131 import *
import random

sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b

seen = set()
for p in (ROOT / "docs/research").glob("*/*.json"):
    if not (p.name.startswith("OPEN") or p.name == "PLAN130.json"):
        continue
    try:
        v = read(p)
        rows = v.get("openings", []) if isinstance(v, dict) else []
        if p.name == "PLAN130.json":
            rows = [x for p in v["panels"].values() for x in p]
        for x in rows:
            if isinstance(x, dict) and len(x.get("moves", [])) == 4:
                h = x["moves"]
                seen.add(b.canonical(h[::2], h[1::2]))
    except (ValueError, AttributeError):
        pass
p = (
    ROOT.parent
    / "quartz_p2_native_20261201/docs/research/quartz_p2_native_20261201/heldout_openings.json"
)
if p.exists():
    for x in read(p)["openings"]:
        h = x["moves"]
        seen.add(b.canonical(h[::2], h[1::2]))
rng = random.Random(13120261203)
panels = {}
for split, n in (("dev", 4), ("arena", 12), ("timing", 6)):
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
    D / "PLAN131.json",
    dict(
        budget=32,
        proof_slice=16,
        probe_slots=[4, 12],
        panels=panels,
        model=str(model),
        model_sha=sha(model),
        arms={"Q": 5, "M": 6, "V": 7, "R": 8, "H": 9},
        pairs=[["M", "Q"], ["V", "M"], ["R", "V"], ["H", "R"], ["R", "Q"]],
        cache=False,
        scope="same frozen evaluator within match, exploratory; proof query cap 32 extra; historical catalogue exclusion only",
    ),
)
