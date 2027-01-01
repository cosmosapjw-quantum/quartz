#!/usr/bin/env python3
"""Summary of a train161 pilot tag: held-out search-target loss of every arm against the label arm.

Readout rows: calibration roots 0-127 ("sel", never read during training); the early-stopping rows
(128-255) are reported separately because they chose the epoch. Test-row metrics stored by train161
are not read here. usage: pilotsum161.py TAG
"""

import json
import statistics
import sys
from collections import defaultdict

import engine161 as E

KEYS = ("loss", "ce", "mse", "top1_agreement", "kl_frozen", "raw_regret")


def main(tag):
    base = E.RUN / "learning161" / tag
    lanes = sorted(p.name for p in base.iterdir() if (p / "TRAIN161.json").exists())
    per_lane, gpu = {}, {}
    for lane in lanes:
        d = E.read(base / lane / "TRAIN161.json")
        gpu[lane] = d["cost"]["gpu_wall_s"]
        cells = defaultdict(list)
        for r in d["models"].values():
            cells[(r["arm"], r["width"])].append(r)
        per_lane[lane] = {
            f"{a}_w{h}": dict(
                {k: statistics.mean(r["metrics"]["sel"][k] for r in rs) for k in KEYS},
                es_loss=statistics.mean(r["metrics"]["es"]["loss"] for r in rs),
                best_epoch=statistics.mean(r["best_epoch"] for r in rs),
                seeds=len(rs),
            )
            for (a, h), rs in cells.items()
        }
        per_lane[lane]["unlabelled_rows"] = d["unlabelled_rows"]
    arms = sorted({k.split("_w")[0] for v in per_lane.values() for k in v if "_w" in k})
    widths = sorted(
        {int(k.split("_w")[1]) for v in per_lane.values() for k in v if "_w" in k}
    )
    deltas = {}
    for arm in arms:
        if arm == "L":
            continue
        for h in widths:
            key = f"{arm}_w{h}"
            diffs = [
                per_lane[l][key]["loss"] - per_lane[l][f"L_w{h}"]["loss"]
                for l in lanes
                if key in per_lane[l] and f"L_w{h}" in per_lane[l]
            ]
            ce = [
                per_lane[l][key]["ce"] - per_lane[l][f"L_w{h}"]["ce"]
                for l in lanes
                if key in per_lane[l] and f"L_w{h}" in per_lane[l]
            ]
            rr = [
                per_lane[l][key]["raw_regret"] - per_lane[l][f"L_w{h}"]["raw_regret"]
                for l in lanes
                if key in per_lane[l] and f"L_w{h}" in per_lane[l]
            ]
            if diffs:
                deltas[key] = dict(
                    mean_loss_minus_L=statistics.mean(diffs),
                    mean_ce_minus_L=statistics.mean(ce),
                    mean_raw_regret_minus_L=statistics.mean(rr),
                    lanes_raw_regret_better=sum(d < 0 for d in rr),
                    lanes_better=sum(d < 0 for d in diffs),
                    lanes=len(diffs),
                )
    gap = {}
    for arm in arms:
        for h in widths:
            key, ref = f"{arm}_w{h}", "L_w32"
            diffs = [
                per_lane[l][key]["loss"] - per_lane[l][ref]["loss"]
                for l in lanes
                if key in per_lane[l]
            ]
            rr = [
                per_lane[l][key]["raw_regret"] - per_lane[l][ref]["raw_regret"]
                for l in lanes
                if key in per_lane[l]
            ]
            if diffs:
                gap[key] = dict(
                    mean_loss_minus_L32=statistics.mean(diffs),
                    lanes_within_0_01=sum(d <= 0.01 for d in diffs),
                    mean_raw_regret_minus_L32=statistics.mean(rr),
                    lanes=len(diffs),
                )
    value = dict(
        schema="origin161_pilot_summary/v1",
        tag=tag,
        lanes=lanes,
        readout="calibration roots 0-127 (sel)",
        per_lane=per_lane,
        delta_vs_label_same_width=deltas,
        gap_vs_label_w32=gap,
        gpu_wall_s=gpu,
        gpu_wall_total_s=sum(gpu.values()),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / f"PILOT_{tag}.json", value)
    print(
        "PILOT161",
        tag,
        len(lanes),
        json.dumps(
            {
                k: (round(v["mean_loss_minus_L"], 4), v["lanes_better"])
                for k, v in deltas.items()
            }
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
