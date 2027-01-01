#!/usr/bin/env python3
"""Independent verification of Origin165 C05 (timing + ab-initio speed + G4 budget + G5d server audit)."""

import math
import sys

import numpy as np

import common165 as C
import engine165 as E


def main():
    tm = C.read(E.RUN / "timing165" / "TIMING165.json")
    ab = C.read(E.RUN / "timing165" / "ABINITIO_SPEED165.json")
    rg = C.read(E.RUN / "regime165" / "REGIME165.json")
    sa = C.read(E.RUN / "timing165" / "TT_SERVER_AUDIT165.json")
    c02 = C.read(C.D / "C02_CHECK.json")
    problems = []

    recomp_v2_mism = 0
    recomp_v5eb_mism = 0
    recomp_reuse_32, recomp_reuse_128 = {}, {}
    recomp_v5eb_32, recomp_v5eb_128 = {}, {}
    for lane in E.lanes():
        meta = C.read(E.RUN / "timing165" / f"{lane}.json")
        npz = E.RUN / "timing165" / f"{lane}.npz"
        if E.sha(npz) != meta["npz_sha256"]:
            problems.append(f"{lane}:npz_sha")
        a = np.load(npz)
        for arm in ("b165_V2", "b165_reuse"):
            recomp_v2_mism += int((a[f"chosen__{arm}"] != a["chosen__b164_V2"]).sum())
        recomp_v5eb_mism += int(
            (a["chosen__b165_V5eb_rb0"] != a["chosen__b165_V5eb"]).sum()
        )
        v2_165 = a["process__b165_V2"].min(2).astype(float)
        v2_164 = a["process__b164_V2"].min(2).astype(float)
        recomp_reuse_32[lane] = math.exp(
            float(np.log(v2_165[:, 0] / a["process__b165_reuse"].min(2)[:, 0]).mean())
        )
        recomp_reuse_128[lane] = math.exp(
            float(np.log(v2_165[:, 1] / a["process__b165_reuse"].min(2)[:, 1]).mean())
        )
        recomp_v5eb_32[lane] = math.exp(
            float(np.log(v2_164[:, 0] / a["process__b165_V5eb"].min(2)[:, 0]).mean())
        )
        recomp_v5eb_128[lane] = math.exp(
            float(np.log(v2_164[:, 1] / a["process__b165_V5eb"].min(2)[:, 1]).mean())
        )
        if (
            abs(recomp_v5eb_128[lane] - tm["per_lane"][lane]["ratio_v5eb_process_N128"])
            > 1e-9
        ):
            problems.append(f"{lane}:v5eb_ratio_mismatch")

    recomp_mism = recomp_v2_mism + recomp_v5eb_mism
    if recomp_mism != 0 or tm["total_value_identical_mismatches"] != 0:
        problems.append(f"value_identical_mismatches({recomp_mism})")

    q_cnt = {arm: 0 for arm in ("V2", "V5_eb")}
    o15 = {arm: 0 for arm in ("V2", "V5_eb")}
    o30 = {arm: 0 for arm in ("V2", "V5_eb")}
    for lane in E.lanes():
        d = C.read(E.RUN / "regime165" / f"{lane}.json")
        for m in d["models"].values():
            for arm in ("V2", "V5_eb"):
                for r in m["records"][arm]:
                    q_cnt[arm] += 1
                    o15[arm] += int(r["cpu_ns"] > 1.5 * r["budget_ns"])
                    o30[arm] += int(r["cpu_ns"] > 3.0 * r["budget_ns"])
    g4_ok = bool(
        q_cnt["V2"] == 8832
        and q_cnt["V5_eb"] == 8832
        and o15["V5_eb"] <= o15["V2"]
        and o30["V5_eb"] == 0
    )
    if g4_ok != rg["g4_pass"] or not g4_ok:
        problems.append("g4_failed")

    v5s = sa["v5eb_stress"]
    rb0 = sa["rollback0_control"]
    g5d_ok = bool(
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
        problems.append("g5d_failed")

    gm = lambda d, ls: math.exp(float(np.mean([math.log(d[l]) for l in ls])))
    r32 = tm["ratios"]["reuse_process_N32"]
    r128 = tm["ratios"]["reuse_process_N128"]
    v32 = tm["ratios"]["v5eb_process_N32"]
    v128 = tm["ratios"]["v5eb_process_N128"]
    g5_ok = bool(
        gm(recomp_reuse_128, E.LARGE12) >= 1.00
        and gm(recomp_v5eb_128, E.LARGE12) >= 1.00
        and min(recomp_reuse_32.values()) >= 0.95
        and min(recomp_reuse_128.values()) >= 0.95
        and min(recomp_v5eb_32.values()) >= 0.95
        and min(recomp_v5eb_128.values()) >= 0.95
        and r32["ci95"][0] >= 1.00
        and r128["ci95"][0] >= 1.00
        and v32["ci95"][0] >= 1.00
        and v128["ci95"][0] >= 1.00
    )
    if not g5_ok:
        problems.append("g5_failed")

    res = dict(
        stage="C05",
        pass_=bool(not problems and g4_ok and g5_ok and g5d_ok),
        problems=problems,
        value_identical_mismatches=recomp_mism,
        g4_pass=g4_ok,
        g5_pass=g5_ok,
        g5d_pass=g5d_ok,
        reuse_ratios=dict(
            N32=r32["ratio"],
            N128=r128["ratio"],
            large12_N128=gm(recomp_reuse_128, E.LARGE12),
            min_N128=min(recomp_reuse_128.values()),
        ),
        v5eb_ratios=dict(
            N32=v32["ratio"],
            N128=v128["ratio"],
            large12_N128=gm(recomp_v5eb_128, E.LARGE12),
            min_N128=min(recomp_v5eb_128.values()),
        ),
        abinitio_speed=dict(
            macro_w8=ab["macro_iter_ratio_w8_vs_w32"],
            macro_w16=ab["macro_iter_ratio_w16_vs_w32"],
            action_bound_w8=ab["action_bound_iter_ratio_w8_vs_w32"],
            action_bound_w16=ab["action_bound_iter_ratio_w16_vs_w32"],
        ),
        regime=dict(queries=q_cnt, over_1_5=o15, over_3=o30),
        server_audit=dict(
            queries=v5s["queries"],
            max_pool_mib=v5s["max_pool_mib"],
            rss_drift_mib=v5s["rss_drift_r20_to_end_mib"],
            rb0_pool_bytes=rb0["max_pool_bytes"],
            hits=v5s["final_pool_stats"].get("tt_pool_hits"),
        ),
    )
    res["pass"] = bool(res.pop("pass_"))
    C.write(C.RUN / "pending_stage_drafts" / "C05_CHECK.json", res)
    print(
        "CHECK165 C05:",
        res["pass"],
        "problems=",
        problems,
        "v5eb=",
        res["v5eb_ratios"],
        "ab=",
        res["abinitio_speed"],
    )
    if not res["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
