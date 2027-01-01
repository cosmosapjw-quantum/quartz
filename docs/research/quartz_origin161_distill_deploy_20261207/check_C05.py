#!/usr/bin/env python3
"""C05 check: timing panel integrity and an independent recomputation of the point estimates.

Per lane: producer SHA and array SHA; the 64 roots are the first 64 Origin159 test roots; every query ran exactly
N iterations; the chosen move is identical across the three bundle arms for every (root, N, repeat) (decisions
unchanged); the width panel used the C04 L-arm models of widths 32/64/128 (seed 1595101) with their registered SHA.
Recomputation without analysis161: per root the minimum CPU over the three repeats; per lane the geometric mean of
the paired ratios; lanes averaged in log within family, six families equal; compared with TIMING161.json.
"""

import gzip
import json
import math

import numpy as np

import common161 as C
import engine161 as E


def main():
    producer = C.sha(C.D / "timing161.py")
    t = C.read(C.RUN / "timing161" / "TIMING161.json")
    problems, lane_log = {}, {}
    for lane in E.lanes():
        meta = C.read(C.RUN / "timing161" / f"{lane}.json")
        a = np.load(C.RUN / "timing161" / f"{lane}.npz")
        bad = []
        if (
            meta["producer_sha256"] != producer
            or C.sha(C.RUN / "timing161" / f"{lane}.npz") != meta["npz_sha256"]
        ):
            bad.append("sha")
        with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as f:
            ids = [r["id"] for r in json.load(f)[:64]]
        if meta["roots"] != ids:
            bad.append("roots")
        for panel, arms in (
            ("bundle", meta["bundle_arms"]),
            ("widths", ["w32", "w64", "w128"]),
        ):
            for arm in arms:
                it = a[f"{panel}__iters__{arm}"]
                if not ((it[:, 0, :] == 32).all() and (it[:, 1, :] == 128).all()):
                    bad.append(f"iterations:{panel}:{arm}")
        ref = a["bundle__chosen__b160_V"]
        if not all(
            (a[f"bundle__chosen__{arm}"] == ref).all() for arm in meta["bundle_arms"]
        ):
            bad.append("decisions")
        train = C.read(C.RUN / "learning161" / "c04" / lane / "TRAIN161.json")
        for h, path in zip((32, 64, 128), meta["width_models"]):
            if C.sha(path) != train["models"][f"L_w{h}_s1595101"]["sha256"]:
                bad.append(f"width_model:{h}")
        cpu = {
            arm: a[f"bundle__cpu__{arm}"].min(axis=2).astype(float)
            for arm in meta["bundle_arms"]
        }
        for j, n in enumerate((32, 128)):
            lane_log[(lane, n)] = float(
                np.mean(np.log(cpu["b160_V"][:, j] / cpu["b161_V2"][:, j]))
            )
        if (
            abs(math.exp(lane_log[(lane, 128)]) - t["per_lane"][lane]["ratio_N128"])
            > 1e-9
        ):
            bad.append("lane_ratio")
        if bad:
            problems[lane] = bad
    macro = {}
    for n in (32, 128):
        fams = {}
        for lane in E.lanes():
            fams.setdefault(E.family(lane), []).append(lane_log[(lane, n)])
        macro[n] = math.exp(float(np.mean([np.mean(v) for v in fams.values()])))
    agree = all(
        abs(macro[n] - t["bundle_ratio_V_over_V2"][str(n)]["ratio"]) < 1e-9
        for n in (32, 128)
    )
    checks = dict(
        lanes_23=len(lane_log) == 46, integrity=not problems, macro_recomputed=agree
    )
    value = dict(
        stage="C05",
        checks=checks,
        problems=problems,
        macro_ratio_V_over_V2=macro,
        per_lane_ratio={
            f"{l}|N{n}": math.exp(v) for (l, n), v in sorted(lane_log.items())
        },
    )
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C05_CHECK.json", value)
    print(
        "C05_CHECK",
        json.dumps(
            dict(passed=value["pass"], checks=checks, problems=problems, macro=macro)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
