#!/usr/bin/env python3
"""Independent verification of Origin164 C05 (paired timing across 6 arms + G4 budget contract + G5d server audit)."""

import json
import math
import sys

import numpy as np

import common164 as C
import engine164 as E


def main():
    tm = C.read(E.RUN / "timing164" / "TIMING164.json")
    rg = C.read(E.RUN / "regime164" / "REGIME164.json")
    sa = C.read(E.RUN / "timing164" / "TT_SERVER_AUDIT164.json")
    c02 = C.read(C.D / "C02_CHECK.json")
    problems = []

    recomp_v2_mism = 0
    recomp_v4_mism = 0
    recomp_reuse_32, recomp_reuse_128 = {}, {}
    recomp_v5_32, recomp_v5_128 = {}, {}
    for lane in E.lanes():
        meta = C.read(E.RUN / "timing164" / f"{lane}.json")
        npz = E.RUN / "timing164" / f"{lane}.npz"
        if E.sha(npz) != meta["npz_sha256"]:
            problems.append(f"{lane}:npz_sha")
        a = np.load(npz)
        for arm in ("b164_V2", "b164_reuse"):
            recomp_v2_mism += int((a[f"chosen__{arm}"] != a["chosen__b163_V2"]).sum())
        for arm in ("b164_V5", "b164_V4_rb0"):
            recomp_v4_mism += int((a[f"chosen__{arm}"] != a["chosen__b164_V4"]).sum())
        v2_164 = a["process__b164_V2"].min(2).astype(float)
        v2_163 = a["process__b163_V2"].min(2).astype(float)
        recomp_reuse_32[lane] = math.exp(
            float(np.log(v2_164[:, 0] / a["process__b164_reuse"].min(2)[:, 0]).mean())
        )
        recomp_reuse_128[lane] = math.exp(
            float(np.log(v2_164[:, 1] / a["process__b164_reuse"].min(2)[:, 1]).mean())
        )
        recomp_v5_32[lane] = math.exp(
            float(np.log(v2_163[:, 0] / a["process__b164_V5"].min(2)[:, 0]).mean())
        )
        recomp_v5_128[lane] = math.exp(
            float(np.log(v2_163[:, 1] / a["process__b164_V5"].min(2)[:, 1]).mean())
        )
        if (
            abs(
                recomp_reuse_128[lane]
                - tm["per_lane"][lane]["ratio_reuse_process_N128"]
            )
            > 1e-9
        ):
            problems.append(f"{lane}:reuse_ratio_mismatch")
        if (
            abs(recomp_v5_128[lane] - tm["per_lane"][lane]["ratio_v5_process_N128"])
            > 1e-9
        ):
            problems.append(f"{lane}:v5_ratio_mismatch")

    recomp_mism = recomp_v2_mism + recomp_v4_mism
    if recomp_mism != 0 or tm["total_value_identical_mismatches"] != 0:
        problems.append(f"value_identical_mismatches({recomp_mism})")

    # Recompute G4 from raw regime JSONs
    q_cnt = {arm: 0 for arm in ("V2", "V5")}
    o15 = {arm: 0 for arm in ("V2", "V5")}
    o30 = {arm: 0 for arm in ("V2", "V5")}
    for lane in E.lanes():
        d = C.read(E.RUN / "regime164" / f"{lane}.json")
        for m in d["models"].values():
            for arm in ("V2", "V5"):
                for r in m["records"][arm]:
                    q_cnt[arm] += 1
                    o15[arm] += int(r["cpu_ns"] > 1.5 * r["budget_ns"])
                    o30[arm] += int(r["cpu_ns"] > 3.0 * r["budget_ns"])
    if q_cnt["V2"] != 8832 or q_cnt["V5"] != 8832:
        problems.append("regime_query_count")
    g4_ok = (o15["V5"] <= o15["V2"]) and (o30["V5"] == 0)
    if g4_ok != rg["g4_pass"]:
        problems.append("g4_mismatch")

    # Verify G5d server audit independently
    v5s = sa["v5_stress"]
    rb0 = sa["rollback0_control"]
    g5d_ok = (
        v5s["queries"] == 4600
        and v5s["max_pool_bytes"] <= 32 * 1024 * 1024
        and v5s["rss_drift_r20_to_end_mib"] <= 16.0
        and v5s["final_pool_stats"].get("tt_pool_hits", 0) > 10000
        and rb0["max_pool_bytes"] == 0
        and rb0["final_pool_stats"].get("tt_pool_hits", 0) == 0
        and c02["mismatches"]["I4"] == 0
        and c02["rollback_disabled_reuse_count"] == c02["totals"]["I4"]
        and c02["interleaved_cap4"]["mismatches"] == 0
        and c02["interleaved_cap4"]["within_cap"]
    )
    if not g5d_ok or not sa["g5d_server_audit_pass"]:
        problems.append("g5d_server_audit_failed")

    gm = lambda d, ls: math.exp(float(np.mean([math.log(d[l]) for l in ls])))
    small11 = [l for l in E.lanes() if l not in E.LARGE12]
    r32 = tm["ratios"]["reuse_process_N32"]
    r128 = tm["ratios"]["reuse_process_N128"]
    v5_32 = tm["ratios"]["v5_process_N32"]
    v5_128 = tm["ratios"]["v5_process_N128"]
    p3a = (
        gm(recomp_reuse_128, E.LARGE12) >= 1.00
        and gm(recomp_v5_128, E.LARGE12) >= 1.00
        and min(recomp_reuse_32.values()) >= 0.95
        and min(recomp_reuse_128.values()) >= 0.95
        and min(recomp_v5_32.values()) >= 0.95
        and min(recomp_v5_128.values()) >= 0.95
        and r32["ci95"][0] >= 1.00
        and r128["ci95"][0] >= 1.00
        and v5_32["ci95"][0] >= 1.00
        and v5_128["ci95"][0] >= 1.00
        and g4_ok
    )
    p3b = g5d_ok

    out = dict(
        stage="C05",
        value_identical_mismatches=recomp_mism,
        v2_mismatches=recomp_v2_mism,
        v4_v5_rb0_mismatches=recomp_v4_mism,
        regime=dict(queries=q_cnt, over_1_5=o15, over_3=o30, g4_pass=g4_ok),
        server_audit=dict(
            g5d_pass=g5d_ok,
            queries=v5s["queries"],
            max_pool_mib=v5s["max_pool_mib"],
            rss_round20_mib=v5s["rss_round20_mib"],
            rss_final_mib=v5s["rss_final_mib"],
            rss_drift_mib=v5s["rss_drift_r20_to_end_mib"],
            hits=v5s["final_pool_stats"].get("tt_pool_hits"),
            cap_evicts=v5s["final_pool_stats"].get("tt_pool_cap_evicts"),
            rb0_max_pool_bytes=rb0["max_pool_bytes"],
            atexit_profile=v5s["atexit_profile"],
        ),
        ratios=dict(
            control_N32=tm["ratios"]["control_process_N32"],
            control_N128=tm["ratios"]["control_process_N128"],
            reuse_N32=r32,
            reuse_N128=r128,
            v4_N32=tm["ratios"]["v4_process_N32"],
            v4_N128=tm["ratios"]["v4_process_N128"],
            v5_N32=v5_32,
            v5_N128=v5_128,
            v4_rb0_N32=tm["ratios"]["v4_rb0_process_N32"],
            v4_rb0_N128=tm["ratios"]["v4_rb0_process_N128"],
        ),
        subsets=dict(
            reuse_large12_N128=gm(recomp_reuse_128, E.LARGE12),
            reuse_small11_N32=gm(recomp_reuse_32, small11),
            reuse_small11_N128=gm(recomp_reuse_128, small11),
            reuse_min_lane_N32=min(recomp_reuse_32.items(), key=lambda kv: kv[1]),
            reuse_min_lane_N128=min(recomp_reuse_128.items(), key=lambda kv: kv[1]),
            v5_large12_N128=gm(recomp_v5_128, E.LARGE12),
            v5_small11_N32=gm(recomp_v5_32, small11),
            v5_small11_N128=gm(recomp_v5_128, small11),
            v5_min_lane_N32=min(recomp_v5_32.items(), key=lambda kv: kv[1]),
            v5_min_lane_N128=min(recomp_v5_128.items(), key=lambda kv: kv[1]),
        ),
        predictions=dict(P3a=p3a, P3b=p3b),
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
                g4=g4_ok,
                g5d=g5d_ok,
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
