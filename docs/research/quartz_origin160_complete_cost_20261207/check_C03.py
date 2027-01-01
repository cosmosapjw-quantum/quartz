#!/usr/bin/env python3
"""C03: extra trajectory rows (gen2) and calibration references (refcal).

Checks per lane: 2,048 train2 rows; every row labelled by a 512-iteration teacher; no x256 key
shared with any Origin159 row or repeated inside train2; references for calibration roots 0-127
aligned with the Origin159 calibration rows and computed at 2,048 iterations; receipts carry the
frozen plan SHA. Costs are read from the command receipts.
"""

import glob
import gzip
import json

import numpy as np

import common160 as C
import engine160 as E

OUT = C.RUN / "learning160"


def main():
    plan_sha = E.sha(C.D / "ENGINE_PLAN160.json")
    lanes, problems = {}, []
    for lane in E.lanes():
        g = C.read(OUT / "data" / lane / "GEN160.json")
        a = np.load(OUT / "data" / lane / "train2.npz")
        with gzip.open(OUT / "data" / lane / "train2.rows.json.gz", "rt") as f:
            side = json.load(f)
        keys2 = [row.tobytes() for row in a["x"].astype("<f4")]
        old = set()
        for name in ("test", "calibration", "train", "train_off"):
            old.update(
                row.tobytes()
                for row in np.load(E.OUT159 / "data" / lane / f"{name}.npz")[
                    "x"
                ].astype("<f4")
            )
        with gzip.open(OUT / "reference_cal" / f"{lane}.json.gz", "rt") as f:
            ref = json.load(f)
        with gzip.open(
            E.OUT159 / "data" / lane / "calibration.rows.json.gz", "rt"
        ) as f:
            cal = json.load(f)[:128]
        lane_ok = dict(
            rows=len(side) == 2048 == a["x"].shape[0],
            teacher512=all(r["iterations"] == 512 for r in side),
            no_alias_159=not (set(keys2) & old),
            unique=len(set(keys2)) == len(keys2),
            plan=g["plan_sha256"] == plan_sha == ref["plan_sha256"],
            refcal_aligned=[r["id"] for r in ref["records"]] == [r["id"] for r in cal],
            refcal_2048=all(r["iterations"] == 2048 for r in ref["records"]),
        )
        lanes[lane] = dict(
            lane_ok,
            games=g["train2"]["stats"]["games"],
            alias_skipped=g["train2"]["stats"]["alias"],
            gen_cpu_s=g["allin_cpu_ns"] / 1e9,
            refcal_cpu_s=ref["allin_cpu_ns"] / 1e9,
            teacher_cpu_s=sum(r["cpu_ns"] for r in side) / 1e9,
        )
        if not all(lane_ok.values()):
            problems.append(lane)
    costs = {}
    for kind in ("gen2", "refcal"):
        files = sorted(glob.glob(str(C.RUN / "cost160" / f"{kind}-*.json")))
        costs[kind] = [C.read(f)["cost"] for f in files]
    value = dict(
        stage="C03",
        lanes=lanes,
        problems=problems,
        totals=dict(
            rows=sum(2048 for _ in lanes),
            gen_cpu_s=sum(v["gen_cpu_s"] for v in lanes.values()),
            refcal_cpu_s=sum(v["refcal_cpu_s"] for v in lanes.values()),
            teacher_cpu_s=sum(v["teacher_cpu_s"] for v in lanes.values()),
        ),
        command_costs=costs,
        plan_sha256=plan_sha,
    )
    value["pass"] = not problems and len(lanes) == 23
    C.write(C.RUN / "pending_stage_drafts/C03_CHECK.json", value)
    print(
        "C03_CHECK",
        json.dumps(
            dict(pass_=value["pass"], problems=problems, totals=value["totals"])
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
