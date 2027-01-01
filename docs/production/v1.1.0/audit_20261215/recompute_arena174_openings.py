#!/usr/bin/env python3
"""Sensitivity of the Origin174 C08 bounds to opening reuse (2026-12-15 audit).

Several lanes (tictactoe, othello6/8) reuse openings across pairs, and deterministic engines then replay identical
pairs. The published bootstrap and Hoeffding bound treat every pair as an independent cluster. Here the cluster is
the opening (pairs with the same opening inside one suite and lane are averaged into one cluster), which is the
conservative unit. Same family-uniform macro and alpha_k = 0.05 / 12 as published.
"""

import collections
import json
import math
from pathlib import Path

import numpy as np

RAW = Path(
    "/mnt/extdrive/QuartzResearch/quartz_origin174_prod_run/c08_arena_a3/arena_pairs174.jsonl"
)
rows = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
LO = {"win": 1.0, "draw": 0.5, "loss": 0.0, "cap": 0.0}
pairs = collections.defaultdict(list)
for r in rows:
    pairs[(r["suite"], r["lane"], r["pair"])].append(r)
clusters = collections.defaultdict(list)
for (s, l, p), g in pairs.items():
    clusters[(s, l, g[0]["opening_hash"])].append(
        np.mean([LO[x["outcome_category"]] for x in g])
    )
rng = np.random.default_rng(1215)
alpha = 0.05 / 12
out = {}
for suite in sorted({r["suite"] for r in rows}):
    fam_of = {r["lane"]: r["family"] for r in rows if r["suite"] == suite}
    fams = sorted(set(fam_of.values()))
    lanes_of = {f: sorted(l for l in fam_of if fam_of[l] == f) for f in fams}
    w, x = [], []
    boot = np.zeros(10_000)
    for f in fams:
        for l in lanes_of[f]:
            cs = np.array(
                [
                    np.mean(v)
                    for (s, ll, o), v in clusters.items()
                    if s == suite and ll == l
                ]
            )
            for c in cs:
                w.append(1.0 / (len(fams) * len(lanes_of[f]) * len(cs)))
                x.append(c)
            idx = rng.integers(0, len(cs), size=(10_000, len(cs)))
            boot += cs[idx].mean(axis=1) / (len(fams) * len(lanes_of[f]))
    w, x = np.array(w), np.array(x)
    s2 = float(np.sum(w * w))
    out[suite] = {
        "clusters": len(x),
        "n_eff": 1 / s2,
        "macro_L_opening_weighted": float(np.sum(w * x)),
        "boot95_L": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "hoeffding_lower_L_k3": float(
            np.sum(w * x) - math.sqrt(0.5 * math.log(1 / alpha) * s2)
        ),
    }
Path(__file__).with_name("recompute_arena174_openings.json").write_text(
    json.dumps(out, indent=1) + "\n"
)
for s, v in out.items():
    print(
        s,
        v["clusters"],
        round(v["n_eff"], 1),
        round(v["macro_L_opening_weighted"], 4),
        [round(t, 4) for t in v["boot95_L"]],
        round(v["hoeffding_lower_L_k3"], 4),
    )
