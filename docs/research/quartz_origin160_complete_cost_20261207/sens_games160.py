"""C09 diagnostic (read-only): realized search CPU per move against the per-move budget, and the
game scores restricted to lanes where both sides stayed near the budget. Not part of the frozen
C09 estimand; reported as a sensitivity check."""

import gzip
import json
import sys

import numpy as np

sys.path.insert(
    0,
    "/home/cosmosapjw/quantum/research/quartz_origin160_complete_cost_20261207/docs/research/quartz_origin160_complete_cost_20261207",
)
import analysis160 as A

sel = A.read(A.OUT / "frontier" / "FRONTIER160.json")["selected_width"]
realized, near, items = (
    {},
    {},
    {"V_on_vs_V_off": {}, "frontier_vs_w32": {}, "frontier_smaller_near": {}},
)
for f in sorted((A.RUN / "games160").glob("*.json.gz")):
    v = json.load(gzip.open(f, "rt"))
    lane, B = v["lane"], v["cpu_budget_ns"]
    for key in ("V_on_vs_V_off", "frontier_vs_w32"):
        recs = [r for r in v["records"] if r["matchup"] == key]
        row = {}
        for side, sign in (("candidate", 1), ("baseline", -1)):
            cpu = its = moves = 0
            for r in recs:
                mover = r["candidate_player"] * sign  # the player this side controls
                n = (
                    r["plies"] + (1 if mover == 1 else 0)
                ) // 2  # player 1 moves first from the opening
                cpu += r["search_cpu_ns"][side]
                its += r["iterations"][side]
                moves += n
            row[side] = dict(
                cpu_over_budget=cpu / max(1, moves) / B,
                iterations_per_move=its / max(1, moves),
            )
        ratio = row["candidate"]["cpu_over_budget"] / row["baseline"]["cpu_over_budget"]
        ok = (
            0.95 <= ratio <= 1.05
            and max(
                row["candidate"]["cpu_over_budget"], row["baseline"]["cpu_over_budget"]
            )
            <= 1.5
        )
        realized.setdefault(lane, {})[key] = dict(
            cand_over_budget=round(row["candidate"]["cpu_over_budget"], 3),
            base_over_budget=round(row["baseline"]["cpu_over_budget"], 3),
            cand_its=round(row["candidate"]["iterations_per_move"], 1),
            base_its=round(row["baseline"]["iterations_per_move"], 1),
            realized_ratio=round(ratio, 3),
            near_budget=ok,
        )
        done = [r for r in recs if r["status"] == "completed"]
        if ok and done:
            clusters = [f"{r['seed']}:{r['opening']}" for r in done]
            value = A.Boot(clusters, f"games:{key}:{lane}")(
                [(1 + r["candidate_outcome"]) / 2 for r in done]
            )
            items[key][lane] = value
            if key == "frontier_vs_w32" and sel[lane] < 32:
                items["frontier_smaller_near"][lane] = value
out = dict(realized=realized)
for key, d in items.items():
    m = A.macro(d)
    out[key + "_near_budget"] = dict(
        lanes=sorted(d), score=m["value"], ci95=m["ci95"], families=m["families"]
    )
    print("NEAR", key, json.dumps(out[key + "_near_budget"]))
for lane, d in sorted(realized.items()):
    print("REAL", lane, json.dumps(d))
A.write(A.RUN / "pending_stage_drafts" / "C09_SENSITIVITY.json", out)
