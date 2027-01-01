from checkpoint135 import *
import random

sys.path.insert(0, str(ROOT / "scripts/p2"))
import p2bench as b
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
for r in read(RUN / "historical135.json"):
    seen.add(r["family"])
historical = len(seen)
rng = random.Random(13520261203)
panels = {}
for split, n in (("dev", 3), ("arena", 12), ("timing", 6)):
    rows = []
    for _ in range(n):
        while True:
            h = rng.sample(range(49), 4)
            k = family(h)
            if k not in seen:
                break
        seen.add(k)
        rows.append(dict(opening_id="O4_" + "_".join(map(str, h)), moves=h, family=k))
    panels[split] = rows
old = read(
    ROOT
    / "docs/research/quartz_origin134_incremental_metacontrol_20261203/PLAN134.json"
)
assert sha(old["model"]) == old["model_sha"]
write(
    D / "PLAN135.json",
    dict(
        budget=32,
        slots=[4, 12],
        proof_cap=16,
        panels=panels,
        model=old["model"],
        model_sha=old["model_sha"],
        calibration_sha=sha(D / "CALIBRATION135.json"),
        modes=["B", "A", "D", "AD", "V", "AV", "E", "N"],
        pairs=[["V", "B"], ["AV", "B"], ["N", "B"], ["V", "N"]],
        historical_opening_catalogue=historical,
        scope="B/A/D/AD matched native histories, B16/32/64; V/AV/N against B and V/N actual color swaps; E equals V for all four fitted cells, verify on development only, no duplicated strength credit. Same frozen evaluator and caps. No original P2.",
    ),
)
commit(
    "C01",
    "Freeze same-evaluator prospective pairs and technical panels",
    [
        D / "PLAN135.json",
        D / "plan135.py",
        md(
            "C01.md",
            "Frozen B32 proof cap16 and slots4/12. New disjoint D4 opening families relative to parsed prior catalog and historical training. B/A/D/AD exact parity B16/32/64; V/B, AV/B, N/B, V/N prospective color-swapped native games. E/V full fitted decisions equal: development equivalence, no duplicate arena credit. No P2 claim.",
        ),
    ],
)
commit(
    "C02",
    "Map historical pre-query features to native controller",
    [
        md(
            "C02.md",
            "proof130_graph133::plan133, seed133 and purchase133, proof111::Frontier119 with_index134, proof130::run130 mode18; reference134 Python eager replay. Pre-query table at and need==1, no outcome leakage; early both cells reject so bypass planner. E/V same fitted gate. Scope frozen rule and evaluator.",
        )
    ],
)
commit(
    "C03",
    "Bind separate logical and paid debit and instrument costs",
    [
        md(
            "C03.md",
            "A slot-local depth<=3 fact map with original precedence; D memo pair endpoints and defer path. Gate no-buy changes no proof facts/visits. Linux CLOCK_THREAD_CPUTIME_ID for planner/seed/whole probe and loop, wall independently; measurements include telemetry overhead, no cost model trained on test. Independent reference will validate banded seed size and policy gate, full trace and NN caps.",
        )
    ],
)
