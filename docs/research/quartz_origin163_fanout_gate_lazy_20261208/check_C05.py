#!/usr/bin/env python3
"""Independent verification of Origin163 C05 (paired timing across 6 arms + G4 budget contract)."""

import json
import math
import sys

import numpy as np

import common163 as C
import engine163 as E


def main():
    tm = C.read(E.RUN / "timing163" / "TIMING163.json")
    rg = C.read(E.RUN / "regime163" / "REGIME163.json")
    problems = []
    # Independently recompute decision identity and per-lane ratios from raw .npz files
    recomp_mism = 0
    recomp_reuse_128 = {}
    recomp_reuse_32 = {}
    recomp_lp_128 = {}
    recomp_lz_128 = {}
    for lane in E.lanes():
        meta = C.read(E.RUN / "timing163" / f"{lane}.json")
        npz = E.RUN / "timing163" / f"{lane}.npz"
        if E.sha(npz) != meta["npz_sha256"]:
            problems.append(f"{lane}:npz_sha")
        a = np.load(npz)
        for arm in ("b163_V2", "b163_lazy162", "b163_lazypref", "b163_reuse"):
            recomp_mism += int((a[f"chosen__{arm}"] != a["chosen__b161_V2"]).sum())
        v2 = a["process__b163_V2"].min(2).astype(float)
        recomp_reuse_32[lane] = math.exp(
            float(np.log(v2[:, 0] / a["process__b163_reuse"].min(2)[:, 0]).mean())
        )
        recomp_reuse_128[lane] = math.exp(
            float(np.log(v2[:, 1] / a["process__b163_reuse"].min(2)[:, 1]).mean())
        )
        recomp_lp_128[lane] = math.exp(
            float(np.log(v2[:, 1] / a["process__b163_lazypref"].min(2)[:, 1]).mean())
        )
        recomp_lz_128[lane] = math.exp(
            float(np.log(v2[:, 1] / a["process__b163_lazy162"].min(2)[:, 1]).mean())
        )
        if (
            abs(
                recomp_reuse_128[lane]
                - tm["per_lane"][lane]["ratio_reuse_process_N128"]
            )
            > 1e-9
        ):
            problems.append(f"{lane}:ratio_mismatch")
    if recomp_mism != 0 or tm["total_value_identical_mismatches"] != 0:
        problems.append(f"value_identical_mismatches({recomp_mism})")

    # Recompute G4 from raw regime JSONs
    q_cnt = {arm: 0 for arm in ("V2", "V4")}
    o15 = {arm: 0 for arm in ("V2", "V4")}
    o30 = {arm: 0 for arm in ("V2", "V4")}
    for lane in E.lanes():
        d = C.read(E.RUN / "regime163" / f"{lane}.json")
        for m in d["models"].values():
            for arm in ("V2", "V4"):
                for r in m["records"][arm]:
                    q_cnt[arm] += 1
                    o15[arm] += int(r["cpu_ns"] > 1.5 * r["budget_ns"])
                    o30[arm] += int(r["cpu_ns"] > 3.0 * r["budget_ns"])
    if q_cnt["V2"] != 8832 or q_cnt["V4"] != 8832:
        problems.append("regime_query_count")
    g4_ok = (o15["V4"] <= o15["V2"]) and (o30["V4"] == 0)
    if g4_ok != rg["g4_pass"]:
        problems.append("g4_mismatch")

    gm = lambda d, ls: math.exp(float(np.mean([math.log(d[l]) for l in ls])))
    small11 = [l for l in E.lanes() if l not in E.LARGE12]
    p3a = gm(recomp_lp_128, E.LARGE12) > gm(recomp_lz_128, E.LARGE12)
    p3b = (
        gm(recomp_reuse_128, E.LARGE12) >= 1.00
        and min(recomp_reuse_32.values()) >= 0.95
        and min(recomp_reuse_128.values()) >= 0.95
    )
    r32 = tm["ratios"]["reuse_process_N32"]
    r128 = tm["ratios"]["reuse_process_N128"]
    v4_32 = tm["ratios"]["v4_process_N32"]
    v4_128 = tm["ratios"]["v4_process_N128"]
    p3c = (
        gm(recomp_reuse_32, small11) >= 1.15
        and gm(recomp_reuse_128, small11) >= 1.05
        and r32["ci95"][0] >= 1.00
        and r128["ci95"][0] >= 1.00
        and v4_32["ci95"][0] >= 1.00
        and v4_128["ci95"][0] >= 1.00
        and g4_ok
    )

    out = dict(
        stage="C05",
        value_identical_mismatches=recomp_mism,
        regime=dict(queries=q_cnt, over_1_5=o15, over_3=o30, g4_pass=g4_ok),
        ratios=dict(
            control_N32=tm["ratios"]["control_process_N32"],
            control_N128=tm["ratios"]["control_process_N128"],
            lazy162_N32=tm["ratios"]["lazy162_process_N32"],
            lazy162_N128=tm["ratios"]["lazy162_process_N128"],
            lazypref_N32=tm["ratios"]["lazypref_process_N32"],
            lazypref_N128=tm["ratios"]["lazypref_process_N128"],
            reuse_N32=r32,
            reuse_N128=r128,
            v4_N32=v4_32,
            v4_N128=v4_128,
        ),
        subsets=dict(
            lazy162_large12_N128=gm(recomp_lz_128, E.LARGE12),
            lazypref_large12_N128=gm(recomp_lp_128, E.LARGE12),
            reuse_large12_N128=gm(recomp_reuse_128, E.LARGE12),
            reuse_small11_N32=gm(recomp_reuse_32, small11),
            reuse_small11_N128=gm(recomp_reuse_128, small11),
            reuse_min_lane_N32=min(recomp_reuse_32.items(), key=lambda kv: kv[1]),
            reuse_min_lane_N128=min(recomp_reuse_128.items(), key=lambda kv: kv[1]),
        ),
        predictions=dict(P3a=p3a, P3b=p3b, P3c=p3c),
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C05_CHECK.json", out)
    print(
        "C05_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                preds=out["predictions"],
                subsets=out["subsets"],
                g4=g4_ok,
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
