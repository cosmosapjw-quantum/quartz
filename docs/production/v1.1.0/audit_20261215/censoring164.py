#!/usr/bin/env python3
"""How much of the Origin163 C09 game panels rests on completed games only (2026-12-15 audit).

GAMES163.json scores a lane on completed games and drops games that hit the ply limit. For each panel, compare the
published completed-only six-family macro with Manski bounds that keep every game (a censored game counted as a
loss for the lower bound, a win for the upper bound, a draw for the midpoint). Reads only; writes one JSON.
"""

import json
from pathlib import Path

import numpy as np

G = json.loads(
    Path(
        "/home/cosmosapjw/quantum/research/quartz_origin164_symmetry_regating_hetero_run_20261208/games164/GAMES164.json"
    ).read_text()
)
FAM = {
    "tictactoe": "tictactoe",
    "gravity_connect4": "connect4",
    "hex5": "hex",
    "chess": "chess",
    "chess960": "chess",
}
out = {}
for name, panel in G["panels"].items():
    lanes = panel.get("per_lane", {})
    fam = {}
    tot = {"games": 0, "completed": 0}
    for lane, v in lanes.items():
        f = FAM.get(
            lane,
            "go"
            if lane.startswith("go") and not lane.startswith("gomoku")
            else (
                "gomoku"
                if lane.startswith("gomoku") or lane.startswith("rapfi")
                else lane
            ),
        )
        n, c = v["games"], v["completed"]
        pts = v.get("points", 0.0) or 0.0
        cens = n - c
        tot["games"] += n
        tot["completed"] += c
        fam.setdefault(f, []).append(
            {
                "completed_only": (pts / c) if c else None,
                "L": pts / n,
                "U": (pts + cens) / n,
                "mid": (pts + 0.5 * cens) / n,
                "censored_share": cens / n,
                "lane": lane,
            }
        )

    def macro(key):
        vals = []
        for f, ls in fam.items():
            xs = [x[key] for x in ls if x[key] is not None]
            if xs:
                vals.append(float(np.mean(xs)))
        return float(np.mean(vals)) if vals else None

    heavy = sorted(
        (x["lane"], round(x["censored_share"], 3))
        for ls in fam.values()
        for x in ls
        if x["censored_share"] > 0.5
    )
    out[name] = {
        "games": tot["games"],
        "completed": tot["completed"],
        "censored_share": 1 - tot["completed"] / tot["games"],
        "published_score": panel.get("score")
        or panel.get("macro")
        or panel.get("macro_score"),
        "completed_only_macro": macro("completed_only"),
        "manski_L": macro("L"),
        "manski_U": macro("U"),
        "midpoint": macro("mid"),
        "lanes_over_half_censored": heavy,
    }
Path(__file__).with_name("censoring164.json").write_text(
    json.dumps(out, indent=1) + "\n"
)
for k, v in out.items():
    print(
        k,
        json.dumps(
            {
                kk: (round(vv, 4) if isinstance(vv, float) else vv)
                for kk, vv in v.items()
            }
        )[:600],
    )
