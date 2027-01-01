#!/usr/bin/env python3
"""Independent re-aggregation of the Origin174 attempt-3 C08 arena (2,560 games) from the raw per-game records.

Written for the 2026-12-15 audit; shares no code with tools/quartz174/arena.py. Reads only; writes one JSON next to
this script. Statistics follow the definitions stated in DECISION_KO.md / METHODS.md:
lane Manski bounds (cap counted 0 or 1), lane -> family -> family-uniform macro, paired opening-cluster bootstrap,
weighted one-sided Hoeffding bound with alpha_k = 0.05 / (k (k + 1)).
"""

import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

RAW = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else "/mnt/extdrive/QuartzResearch/quartz_origin174_prod_run/c08_arena_a3/arena_pairs174.jsonl"
)
OUT = Path(__file__).with_name("recompute_arena174.json")
rows = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]

# 1. status of each game from player A's side, derived from the raw outcome and colour; checked against the label
mismatch = 0
for r in rows:
    if not r["terminal"]:
        status = "cap"
    else:
        v = r["outcome_p1"] * r["a_player"]
        status = "win" if v > 0 else ("loss" if v < 0 else "draw")
    r["_status"] = status
    mismatch += status != r["outcome_category"]

# 2. pairs: same suite, lane, pair id; colours swapped; one opening per pair
pairs = collections.defaultdict(list)
for r in rows:
    pairs[(r["suite"], r["lane"], r["pair"])].append(r)
broken = [
    k
    for k, g in pairs.items()
    if len(g) != 2
    or {x["a_player"] for x in g} != {-1, 1}
    or len({x["opening_hash"] for x in g}) != 1
]
eval_mismatch = sum(r["evaluator_sha256_a"] != r["evaluator_sha256_b"] for r in rows)
# openings reused by more than one pair inside one suite and lane (breaks the independence of clusters)
reuse = collections.Counter()
for (s, l, p), g in pairs.items():
    reuse[(s, l, g[0]["opening_hash"])] += 1
reused_openings = sum(1 for v in reuse.values() if v > 1)

LO = {"win": 1.0, "draw": 0.5, "loss": 0.0, "cap": 0.0}
MID = {"win": 1.0, "draw": 0.5, "loss": 0.0, "cap": 0.5}
rng = np.random.default_rng(20261215)
B = 10_000
result = {
    "raw": str(RAW),
    "raw_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
    "games": len(rows),
    "label_mismatches": mismatch,
    "broken_pairs": len(broken),
    "evaluator_mismatches": eval_mismatch,
    "openings_reused_within_suite_lane": reused_openings,
    "used_continuation": sum(bool(r["used_continuation"]) for r in rows),
    "suites": {},
}

for alpha_label, k in (("k3", 3), ("k5", 5)):
    result[f"alpha_{alpha_label}"] = 0.05 / (k * (k + 1))

for suite in sorted({r["suite"] for r in rows}):
    srows = [r for r in rows if r["suite"] == suite]
    cnt = collections.Counter(r["_status"] for r in srows)
    lanes = sorted({r["lane"] for r in srows})
    fam_of = {r["lane"]: r["family"] for r in srows}
    fams = sorted(set(fam_of.values()))
    lane_stats, lane_pairs_lo, lane_pairs_mid = {}, {}, {}
    for lane in lanes:
        lr = [r for r in srows if r["lane"] == lane]
        c = collections.Counter(r["_status"] for r in lr)
        n = len(lr)
        bl = (c["win"] + 0.5 * c["draw"]) / n
        bu = bl + c["cap"] / n
        ps = sorted({r["pair"] for r in lr})
        lo = np.array(
            [np.mean([LO[x["_status"]] for x in pairs[(suite, lane, p)]]) for p in ps]
        )
        mid = np.array(
            [np.mean([MID[x["_status"]] for x in pairs[(suite, lane, p)]]) for p in ps]
        )
        lane_pairs_lo[lane], lane_pairs_mid[lane] = lo, mid
        idx = rng.integers(0, len(mid), size=(B, len(mid)))
        bm = mid[idx].mean(axis=1)
        lane_stats[lane] = {
            "family": fam_of[lane],
            "games": n,
            "W": c["win"],
            "D": c["draw"],
            "L": c["loss"],
            "C": c["cap"],
            "bound_L": bl,
            "bound_U": bu,
            "mid": 0.5 * (bl + bu),
            "boot95_mid": [
                float(np.quantile(bm, 0.025)),
                float(np.quantile(bm, 0.975)),
            ],
        }
    fam_lanes = {f: [l for l in lanes if fam_of[l] == f] for f in fams}
    macro = {
        key: float(
            np.mean([np.mean([lane_stats[l][key] for l in fam_lanes[f]]) for f in fams])
        )
        for key in ("bound_L", "bound_U", "mid")
    }
    bL = np.zeros(B)
    bM = np.zeros(B)
    for f in fams:
        for l in fam_lanes[f]:
            idx = rng.integers(
                0, len(lane_pairs_lo[l]), size=(B, len(lane_pairs_lo[l]))
            )
            bL += lane_pairs_lo[l][idx].mean(axis=1) / (len(fam_lanes[f]) * len(fams))
            bM += lane_pairs_mid[l][idx].mean(axis=1) / (len(fam_lanes[f]) * len(fams))
    w, xlo = [], []
    for f in fams:
        for l in fam_lanes[f]:
            for x in lane_pairs_lo[l]:
                w.append(1.0 / (len(fams) * len(fam_lanes[f]) * len(lane_pairs_lo[l])))
                xlo.append(x)
    w, xlo = np.array(w), np.array(xlo)
    s2 = float(np.sum(w * w))
    hoeff = {}
    for label, k in (("k3", 3), ("k5", 5)):
        a = 0.05 / (k * (k + 1))
        hoeff[label] = float(np.sum(w * xlo) - math.sqrt(0.5 * math.log(1 / a) * s2))
    result["suites"][suite] = {
        "games": len(srows),
        "W": cnt["win"],
        "D": cnt["draw"],
        "L": cnt["loss"],
        "C": cnt["cap"],
        "families": len(fams),
        "lanes": len(lanes),
        "pooled_score_mid": (cnt["win"] + 0.5 * cnt["draw"] + 0.5 * cnt["cap"])
        / len(srows),
        "macro_bound_L": macro["bound_L"],
        "macro_bound_U": macro["bound_U"],
        "macro_mid": macro["mid"],
        "boot95_macro_L": [
            float(np.quantile(bL, 0.025)),
            float(np.quantile(bL, 0.975)),
        ],
        "boot95_macro_mid": [
            float(np.quantile(bM, 0.025)),
            float(np.quantile(bM, 0.975)),
        ],
        "n_eff": 1.0 / s2,
        "hoeffding_lower_L": hoeff,
        "lanes_below_040_or_upper95_below_050": [
            l
            for l, v in lane_stats.items()
            if v["mid"] < 0.40 or v["boot95_mid"][1] < 0.50
        ],
        "lanes_upper95_within_0_03_of_050": [
            l for l, v in lane_stats.items() if abs(v["boot95_mid"][1] - 0.5) < 0.03
        ],
        "per_lane": lane_stats,
    }

OUT.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps({k: v for k, v in result.items() if k != "suites"}))
for s, v in result["suites"].items():
    print(
        s,
        v["games"],
        f"{v['W']}/{v['D']}/{v['L']}/{v['C']}",
        "manski",
        round(v["macro_bound_L"], 4),
        round(v["macro_bound_U"], 4),
        "bootL",
        [round(x, 4) for x in v["boot95_macro_L"]],
        "hoeffL",
        {k: round(x, 4) for k, x in v["hoeffding_lower_L"].items()},
        "fails",
        v["lanes_below_040_or_upper95_below_050"],
        "near",
        v["lanes_upper95_within_0_03_of_050"],
    )
