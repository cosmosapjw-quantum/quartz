from checkpoint136 import *
import random

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin135_priced_metacontrol_20261203")
)
from calibrate135 import family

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
                seen.add(family(v))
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
rng = random.Random(13620261203)
panels = {}
for split, n in (("calibration", 24), ("holdout", 16), ("timing", 6), ("arena", 8)):
    rows = []
    for i in range(n):
        while True:
            h = rng.sample(range(49), 4)
            k = family(h)
            if k not in seen:
                break
        seen.add(k)
        rows.append(
            dict(
                opening_id="O4_" + "_".join(map(str, h)),
                moves=h,
                family=k,
                budget=32 if i % 2 == 0 else 64,
            )
        )
    panels[split] = rows
old = read(
    ROOT / "docs/research/quartz_origin135_priced_metacontrol_20261203/PLAN135.json"
)
assert sha(old["model"]) == old["model_sha"]
write(
    D / "PLAN136.json",
    dict(
        slots=[4, 12],
        proof_cap=16,
        depth=3,
        panels=panels,
        model=old["model"],
        model_sha=old["model_sha"],
        arms=["F00", "F10", "F01", "F11", "R10", "R01", "L10", "L01"],
        cost=dict(wdl=0.5, regret=0.25, nn=0.25, fresh=0.02, logical=0.01),
        family_min=4,
        shrink=4,
        continuation_budget=32,
        history_catalogue=historical,
        scope="deterministic paired finite-policy outcomes; two roots per family where legal, second root from two N moves; randomized arm order. M trained only on calibration, one slot, heldout independent of fit; no original P2.",
    ),
)
commit(
    "C01",
    "Freeze family-disjoint intervention and technical panels",
    [
        D / "PLAN136.json",
        D / "plan136.py",
        md(
            "C01.md",
            "24 calibration,16 holdout,6 timing,8 arena families D4-excluded from parsed previous catalog. Root at ply4 and ply6 generated using frozen N if legal. Budget alternating32/64 for each family; continuation N32 with fresh per-move memory, actual terminal WDL. Randomized execution order, both potential outcomes measured. One-slot model fitted on calibration only. Scope same X1, not A1 P2.",
        ),
    ],
)
commit(
    "C02",
    "Bind intervention points to actual native receipt semantics",
    [
        md(
            "C02.md",
            "run130 slots4/12, purchase133 plan, frontier and refine132. F00/F10/F01/F11 identical planner and sidecar before interventions; R cap16 and L leaf pivot use previous proof code. Record skip plan in diagnostic F00; compare strict empirical steps and before/plan context. Independent reference135 extended, no fake visits. Native M four digits with at most one nonzero slot.",
        )
    ],
)
commit(
    "C03",
    "Specify epoch cache, paired objective and separate costs",
    [
        md(
            "C03.md",
            "Entry generation cache only valid within immutable graph slot; one key lookup for both endpoints; no cross-slot stale values. F11<=16 and R/M single purchase<=16; paid<=logical; terminal WDL from same finite continuation not minimax. Frozen objective Y=.5W-.25R-.25NN/(B+1)-.02paid/16-.01logical/16, R chosen regret. No recredit for repeat timings or secondary contrasts.",
        )
    ],
)
