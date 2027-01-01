#!/usr/bin/env python3
"""R04 numerical check: fixed-sequence versus Holm step-down width selection on the Origin160 C07 arrays.

Per lane (rows 4,096, early stopped, three seeds averaged per root) and width h in {16, 8, 4, 2}: the
noninferiority null H_h: Delta_h >= delta (Delta = typed regret of width h minus width 32) is tested at
N = 32 and N = 128 with the Origin160 game-cluster bootstrap (same seeds); the bootstrap p-value of a
budget is (1 + #{replicates >= delta}) / (B + 1) and the width p-value is the larger of the two budgets
(intersection-union). Procedures at alpha = 0.05 on calibration roots:
  fixed      16 -> 8 -> 4 -> 2, stop at the first non-rejection (Origin160 C07)
  holm       Holm step-down over the four widths (closed testing with Bonferroni local tests)
The selected width is the smallest rejected width (32 if none). Validation: the selected width's test
upper bounds at both budgets are <= delta.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    "/home/cosmosapjw/quantum/research/quartz_origin160_complete_cost_20261207/docs/research/quartz_origin160_complete_cost_20261207",
)
import analysis160 as A  # read-only use of the Origin160 estimator
import engine161 as E

ALPHA, DELTA, ORDER = 0.05, 0.010, (16, 8, 4, 2)


def lane_pvalues(lane):
    meta = A.read(A.OUT / "frontier" / "r4096" / f"{lane}.json")
    a = np.load(A.OUT / "frontier" / "r4096" / f"{lane}.npz")
    names = meta["models"]
    boots = {
        "cal": A.Boot(meta["calibration_games"], "frontier:cal:" + lane),
        "test": A.Boot(meta["test_games"], "frontier:test:" + lane),
    }

    def per_root(split, h, j):
        idx = [names.index(f"w{h}_F_r4096_es_s{s}") for s in A.SEEDS]
        return a[f"{split}__regret_typed"][idx, j, :].mean(0)

    out = {}
    for split in ("cal", "test"):
        for h in ORDER:
            ps, ups = [], []
            for j in (0, 1):
                _, rep = boots[split](per_root(split, h, j) - per_root(split, 32, j))
                ps.append((1 + np.sum(rep >= DELTA)) / (rep.size + 1))
                ups.append(float(np.percentile(rep, 95)))
            out[(split, h)] = dict(p=max(ps), upper=max(ups))
    return out


def fixed(p):
    chosen = 32
    for h in ORDER:
        if p[h] > ALPHA:
            break
        chosen = h
    return chosen


def holm(p):
    order = sorted(ORDER, key=lambda h: p[h])
    rejected = []
    for i, h in enumerate(order):
        if p[h] <= ALPHA / (len(order) - i):
            rejected.append(h)
        else:
            break
    return min(rejected) if rejected else 32, sorted(rejected)


def main():
    lanes = E.lanes()
    rows = {}
    for lane in lanes:
        pv = lane_pvalues(lane)
        p_cal = {h: pv[("cal", h)]["p"] for h in ORDER}
        f = fixed(p_cal)
        hsel, rejected = holm(p_cal)
        valid = lambda h: h == 32 or pv[("test", h)]["upper"] <= DELTA
        rows[lane] = dict(
            p_cal={str(h): p_cal[h] for h in ORDER},
            fixed=f,
            holm=hsel,
            holm_rejected=rejected,
            fixed_valid=bool(valid(f)),
            holm_valid=bool(valid(hsel)),
            test_upper={str(h): pv[("test", h)]["upper"] for h in ORDER},
        )
    summary = {}
    for proc in ("fixed", "holm"):
        smaller = [l for l, r in rows.items() if r[proc] < 32]
        summary[proc] = dict(
            lanes_smaller=len(smaller),
            validated=sum(rows[l][f"{proc}_valid"] for l in smaller),
            counts={
                str(h): sum(r[proc] == h for r in rows.values())
                for h in (2, 4, 8, 16, 32)
            },
        )
    differ = {
        l: (r["fixed"], r["holm"]) for l, r in rows.items() if r["fixed"] != r["holm"]
    }
    value = dict(
        schema="origin161_stepdown_reanalysis/v1",
        alpha=ALPHA,
        delta=DELTA,
        order=list(ORDER),
        summary=summary,
        lanes_where_procedures_differ=differ,
        per_lane=rows,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / "STEPDOWN161.json", value)
    print("STEPDOWN161", json.dumps(dict(summary=summary, differ=differ)))


if __name__ == "__main__":
    main()
