#!/usr/bin/env python3
"""Independent check of C03 (flat-prior diagnosis): the R06 retraining rule recomputed from DIAG162_C03.json, and the
value-side analysis recomputed from the Origin159 training rows (raw network value and search value by side, against
the concentration of the visit targets)."""

import gzip
import json

import numpy as np

import common162 as C
import engine162 as E

SEVEN = (
    "go13_cn",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
)


def rank(x):
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(a, b):
    ra, rb = rank(np.asarray(a)), rank(np.asarray(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    d = C.read(C.RUN / "diag162" / "DIAG162_C03.json")
    problems = []
    head = {}
    for lane, v in d["lanes"].items():
        nets = [x for x in v["t3_summary"].values() if x is not None]
        h = v["t4_ridge"]["cal_top1"] - max(nets)
        if abs(h - v["headroom"]) > 1e-12:
            problems.append(("headroom", lane))
        head[lane] = h
    with_headroom = [l for l in SEVEN if head[l] >= 0.05]
    if (
        with_headroom != d["rule"]["lanes_with_headroom"]
        or (len(with_headroom) >= 4) != d["rule"]["retrain"]
    ):
        problems.append("rule")
    sides = []
    value = {}
    for lane in E.lanes():
        a = np.load(E.OUT159 / "data" / lane / "train.npz")
        rows = json.load(
            gzip.open(E.OUT159 / "data" / lane / "train.rows.json.gz", "rt")
        )
        par = np.array([len(r["history"]) % 2 for r in rows])
        value[lane] = {}
        for p in (0, 1):
            m = par == p
            vis = a["visits"][m]
            legal = (a["legal"][m] >= 0).sum(1)
            rec = dict(
                raw_value=float(np.median(a["raw_value"][m])),
                search_value=float(np.median(a["value"][m])),
                visited_share=float(np.median((vis > 0).sum(1) / legal)),
                concentration=float(np.median(a["policy"][m].max(1) * legal)),
            )
            value[lane][f"parity{p}"] = rec
            sides.append((lane, p, rec))
    raw = [s[2]["raw_value"] for s in sides]
    out = dict(
        rule=dict(
            headroom={l: head[l] for l in SEVEN},
            lanes_with_headroom=with_headroom,
            retrain=len(with_headroom) >= 4,
        ),
        mlp_cal_top1={l: d["lanes"][l]["mlp"]["cal_top1"] for l in SEVEN},
        ridge_cal_top1={l: d["lanes"][l]["t4_ridge"]["cal_top1"] for l in SEVEN},
        nets_cal_top1={l: d["lanes"][l]["t3_summary"] for l in SEVEN},
        t2_go={l: d["lanes"][l]["t2"] for l in SEVEN if d["lanes"][l]["t2"]},
        value_by_side=value,
        spearman_raw_value_vs_visited_share=spearman(
            raw, [s[2]["visited_share"] for s in sides]
        ),
        spearman_raw_value_vs_concentration=spearman(
            raw, [s[2]["concentration"] for s in sides]
        ),
        seven_value_gap=[
            value[l]["parity0"]["raw_value"] - value[l]["parity1"]["raw_value"]
            for l in SEVEN
        ],
        other_lanes_abs_value_gap_median=float(
            np.median(
                [
                    abs(
                        value[l]["parity0"]["raw_value"]
                        - value[l]["parity1"]["raw_value"]
                    )
                    for l in value
                    if l not in SEVEN
                ]
            )
        ),
        gpu_wall_s=d["gpu_wall_s"],
        gpu=d["gpu"],
        device=d["device"],
    )
    final = dict(stage="C03", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C03_CHECK.json", final)
    print("C03_CHECK", json.dumps(dict(passed=not problems, problems=problems)))
    print(
        json.dumps({k: v for k, v in out.items() if k != "value_by_side"}, indent=1)[
            :3500
        ]
    )


if __name__ == "__main__":
    main()
