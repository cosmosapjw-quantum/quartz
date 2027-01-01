"""Per-lane detail of the C07 frontier (rows 4,096): point estimates and one-sided upper bounds at the
selected width on calibration and test roots, plus the number of game clusters. Read-only."""

import json
import sys

import numpy as np

sys.path.insert(
    0,
    "/home/cosmosapjw/quantum/research/quartz_origin160_complete_cost_20261207/docs/research/quartz_origin160_complete_cost_20261207",
)
import analysis160 as A

fr = A.read(A.OUT / "frontier" / "FRONTIER160.json")
out = {}
for lane in A.lanes():
    rows = 4096
    meta = A.read(A.OUT / "frontier" / f"r{rows}" / f"{lane}.json")
    a = np.load(A.OUT / "frontier" / f"r{rows}" / f"{lane}.npz")
    names = meta["models"]
    bc = A.Boot(meta["calibration_games"], "frontier:cal:" + lane)
    bt = A.Boot(meta["test_games"], "frontier:test:" + lane)

    def per_root(split, h, j):
        idx = [names.index(f"w{h}_F_r{rows}_es_s{s}") for s in A.SEEDS]
        return a[f"{split}__regret_typed"][idx, j, :].mean(0)

    sel = fr["per_lane"][lane]["selected"]
    rec = dict(
        selected=sel,
        validated=fr["per_lane"][lane]["validated"],
        cal_clusters=len(set(meta["calibration_games"])),
        test_clusters=len(set(meta["test_games"])),
    )
    for h in sorted({sel, 2, 16} - {32}):
        for j, n in enumerate((32, 128)):
            for split, boot in (("cal", bc), ("test", bt)):
                pt, bs = boot(per_root(split, h, j) - per_root(split, 32, j))
                rec[f"w{h}_N{n}_{split}"] = [
                    round(pt, 4),
                    round(float(np.percentile(bs, 95)), 4),
                ]
    for j, n in enumerate((32, 128)):
        rec[f"w32_N{n}_test_regret"] = round(float(per_root("test", 32, j).mean()), 4)
    out[lane] = rec
    print(lane, json.dumps(rec))
A.write(A.RUN / "pending_stage_drafts" / "C07_LANES.json", out)
