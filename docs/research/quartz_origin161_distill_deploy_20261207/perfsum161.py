#!/usr/bin/env python3
"""R01 summary: six-family macro of the sampled cost shares of the V-on program (PERF161.json)
next to the Origin160 R01 profile of the V-off program (PERF160.json), and the per-iteration CPU
ratio of the two profiles (different sessions; a diagnostic, not the paired C05 kappa)."""

import json
import sys
from pathlib import Path

import numpy as np

import engine161 as E

FAM = E.family


def macro(per_lane):
    fams = {}
    for lane, v in per_lane.items():
        fams.setdefault(FAM(lane), []).append(v)
    return float(np.mean([np.mean(v) for v in fams.values()]))


def shares(profile):
    groups = sorted({g for r in profile["lanes"].values() for g in r["groups"]})
    return {
        g: macro({l: r["groups"].get(g, 0.0) for l, r in profile["lanes"].items()})
        for g in groups
    }


def main():
    new = E.read(E.RUN / "perf161" / "PERF161.json")
    old = E.read(E.RUN160 / "perf160" / "PERF160.json")
    s_new, s_old = shares(new), shares(old)
    ratio = {
        l: old["lanes"][l]["c_iter_ns"] / new["lanes"][l]["c_iter_ns"]
        for l in new["lanes"]
    }
    value = dict(
        schema="origin161_profile_summary/v1",
        shares_v_on=dict(sorted(s_new.items(), key=lambda kv: -kv[1])),
        shares_v_off_origin160=dict(sorted(s_old.items(), key=lambda kv: -kv[1])),
        c_iter_us_v_on={
            l: round(r["c_iter_ns"] / 1e3, 2) for l, r in new["lanes"].items()
        },
        c_iter_ratio_off_over_on=dict(
            lanes={l: round(v, 3) for l, v in ratio.items()}, macro=macro(ratio)
        ),
        note="profiles from different sessions and loads; the paired estimate is C05 of Origin160",
        native_cpu_seconds=new["native_cpu_seconds"],
        wall_seconds=new["wall_seconds"],
    )
    E.write(E.RUN / "perf161" / "PERFSUM161.json", value)
    print(
        "PERFSUM161",
        json.dumps({k: value[k] for k in ("shares_v_on", "shares_v_off_origin160")}),
        "ratio_macro",
        round(value["c_iter_ratio_off_over_on"]["macro"], 3),
        "native_cpu_s",
        round(value["native_cpu_seconds"], 1),
    )


if __name__ == "__main__":
    main()
