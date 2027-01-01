"""C09 summary helper (read-only): per-lane game scores, censoring, CPU per move, and the frontier
matchup restricted to the lanes whose selected width is below 32 (diagnostic)."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    "/home/cosmosapjw/quantum/research/quartz_origin160_complete_cost_20261207/docs/research/quartz_origin160_complete_cost_20261207",
)
import analysis160 as A

g = A.read(A.OUT / "analysis" / "GAMES160.json")
for key, v in g.items():
    print(
        "MATCHUP",
        key,
        json.dumps({k: v[k] for k in v if k != "families"}),
        json.dumps(v["families"]),
    )
sel = A.read(A.OUT / "frontier" / "FRONTIER160.json")["selected_width"]
items, lanes_out, cpu = {}, {}, {}
for f in sorted((A.RUN / "games160").glob("*.json.gz")):
    with gzip.open(f, "rt") as s:
        v = json.load(s)
    lane = v["lane"]
    for key in ("V_on_vs_V_off", "frontier_vs_w32"):
        recs = [r for r in v["records"] if r["matchup"] == key]
        done = [r for r in recs if r["status"] == "completed"]
        score = (
            float(np.mean([(1 + r["candidate_outcome"]) / 2 for r in done]))
            if done
            else None
        )
        plies = sum(r["plies"] for r in recs)
        cand_cpu = sum(r["search_cpu_ns"]["candidate"] for r in recs)
        base_cpu = sum(r["search_cpu_ns"]["baseline"] for r in recs)
        cand_it = sum(r["iterations"]["candidate"] for r in recs)
        base_it = sum(r["iterations"]["baseline"] for r in recs)
        lanes_out.setdefault(lane, {})[key] = dict(
            completed=len(done),
            censored=sum(r["status"] == "censored" for r in recs),
            score=None if score is None else round(score, 3),
            cpu_ratio=round(cand_cpu / base_cpu, 3),
            iteration_ratio=round(cand_it / base_it, 3),
            budget_ms=v["cpu_budget_ns"] / 1e6,
            plies=plies,
        )
        if key == "frontier_vs_w32" and sel[lane] < 32 and done:
            clusters = [f"{r['seed']}:{r['opening']}" for r in done]
            items[lane] = A.Boot(clusters, f"games:{key}:{lane}")(
                [(1 + r["candidate_outcome"]) / 2 for r in done]
            )
    cpu[lane] = v["allin_cpu_ns"] / 1e9
for lane, d in sorted(lanes_out.items()):
    print("LANE", lane, "sel", sel[lane], json.dumps(d))
m = A.macro(items)
print(
    "FRONTIER_SMALLER_ONLY",
    json.dumps(
        dict(
            lanes=sorted(items),
            score=m["value"],
            ci95=m["ci95"],
            families=m["families"],
        )
    ),
)
print("ALLIN_CPU_S", round(sum(cpu.values()), 1))
A.write(
    A.RUN / "pending_stage_drafts" / "C09_LANES.json",
    dict(
        lanes=lanes_out,
        frontier_smaller_only=dict(
            lanes=sorted(items),
            score=m["value"],
            ci95=m["ci95"],
            families=m["families"],
        ),
        allin_cpu_s_by_lane=cpu,
    ),
)
