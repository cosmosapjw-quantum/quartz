from checkpoint137 import *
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
                "holdout",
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
rng = random.Random(13720261203)
panels = {}
for split, n in (("calibration", 32), ("holdout", 24), ("timing", 6), ("arena", 8)):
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
    ROOT / "docs/research/quartz_origin136_causal_metacontrol_20261203/PLAN136.json"
)
assert sha(old["model"]) == old["model_sha"]
write(
    D / "PLAN137.json",
    dict(
        slots=[4, 12],
        proof_cap=16,
        panels=panels,
        model=old["model"],
        model_sha=old["model_sha"],
        arms=["N", "F10", "L10", "M0300", "T137", "U137"],
        cost=old["cost"],
        continuation_budget=32,
        family_min=4,
        shrink=4,
        history_catalogue=historical,
        fixtures=dict(leaf=[20, 43, 2, 24, 26, 11], memory=[3, 39, 17, 15, 10, 24]),
        scope="separate fixed-root and cross-move interventions, same X1 evaluator; 32 calibration,24 heldout,6 timing,8 arena families; no A1 P2; fit candidate using calibration leave-family-out only, N fallback",
    ),
)
commit(
    "C01",
    "Freeze new family panels and old reproduction fixtures",
    [
        D / "PLAN137.json",
        D / "plan137.py",
        md(
            "C01.md",
            "New D4-disjoint 32 calibration/24 heldout, 6 timing, 8 arena families, fixed X1 and alternating B32/64. Root4 and controlled N continuation to root6; prior known successes fixture-only. Same-state and cross-move cost separate.",
        ),
    ],
)
commit(
    "C02",
    "Bind certificate deletion and graph witness features",
    [
        md(
            "C02.md",
            "Memory131 stores authentic certificates; deletion at explicit target ply before prune; only free mode18 and nonsymmetric memory. Compare full retention, reset, exact-key deletion, probe/nonprobe. T/U gate from hypothetical leaf effects only; no oracle outcome used. Q/AQ memo keyed by immutable Entry address, no unsafe dereference.",
        )
    ],
)
commit(
    "C03",
    "Specify native receipt and independent replay contracts",
    [
        md(
            "C03.md",
            "All raw receipts verify exact rules, logical/fresh cap, strict visits, decision witnesses and authentic stored facts. Memory interventions remove only actual known keys; same future history under controlled N policy. Compare technical B/D/AD/K/AK/Q/AQ, prior binary parity; no production policy promotion.",
        )
    ],
)
