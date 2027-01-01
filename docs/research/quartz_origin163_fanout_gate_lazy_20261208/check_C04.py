#!/usr/bin/env python3
"""Independent verification of Origin163 C04 (Stage-2 GPU repair + calibration-only selection)."""

import json
import sys

import common163 as C
import engine163 as E


def main():
    s2 = C.read(E.RUN / "models163" / "stage2" / "STAGE2_SUMMARY.json")
    sel = C.read(E.RUN / "models163" / "repaired" / "REPAIR163_SELECT.json")
    s1 = C.read(E.RUN / "models163" / "stage1" / "STAGE1_SUMMARY.json")
    problems = []
    per_lane = {}
    if (
        sel["selection_scope"]
        != "cal 0-127 only at N=32 under V3h; zero test-root access"
    ):
        problems.append("selection_scope")
    for lane in E.REPAIR8:
        l2 = s2["lanes"][lane]
        ls = sel["lanes"][lane]
        for mname, mrec in l2["models"].items():
            mp = E.RUN / "models163" / "stage2" / lane / f"{mname}.bin"
            if E.model_identity(mp)["sha256"] != mrec["sha256"]:
                problems.append(f"{lane}:{mname}:sha")
        dep = E.RUN / "models163" / "repaired" / f"{lane}.bin"
        ident = E.model_identity(dep)
        if ident["sha256"] != ls["deployed_sha256"] or ident["hidden"] != 32:
            problems.append(f"{lane}:deployed_sha")
        cands = [k for k in ls["candidates"] if k.startswith("R2_w32_s")]
        want_winner = min(
            cands,
            key=lambda k: (
                round(ls["candidates"][k]["cal_regret_hybrid_N32"], 6),
                ls["candidates"][k]["cal_fanout_N32"],
            ),
        )
        if want_winner != ls["winner"]:
            problems.append(f"{lane}:winner_rule")
        win_bin = E.RUN / "models163" / "stage2" / lane / f"{want_winner}.bin"
        if E.sha(win_bin) != ident["sha256"]:
            problems.append(f"{lane}:deployed_copy_mismatch")
        w = ls["candidates"][want_winner]
        fz = ls["candidates"]["frozen"]
        per_lane[lane] = dict(
            winner=want_winner,
            deployed_sha256=ident["sha256"],
            cal_regret_hyb_N32=w["cal_regret_hybrid_N32"],
            frozen_cal_regret_hyb_N32=fz["cal_regret_hybrid_N32"],
            cal_fanout_N32=w["cal_fanout_N32"],
            frozen_cal_fanout_N32=fz["cal_fanout_N32"],
            cal_raw_v_p0=w["cal_raw_v_p0"],
            cal_raw_v_p1=w["cal_raw_v_p1"],
            gpu_seconds=l2["gpu_seconds"],
        )
    tot_gpu = s1["gpu_seconds_total"] + s2["gpu_seconds_total"]
    if not (0.0 < tot_gpu <= 600.0):
        problems.append(f"total_gpu_budget({tot_gpu:.1f})")
    out = dict(
        stage="C04",
        stage2_gpu_seconds=s2["gpu_seconds_total"],
        combined_c03_c04_gpu_seconds=tot_gpu,
        stage2_host_cpu_seconds=s2["cpu_seconds_total"],
        select_cal_cpu_seconds=sel["cost"]["whole_command_cpu_s"],
        max_cal_fanout_N32=max(v["cal_fanout_N32"] for v in per_lane.values()),
        per_lane=per_lane,
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C04_CHECK.json", out)
    print(
        "C04_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                s2_gpu_s=round(out["stage2_gpu_seconds"], 2),
                tot_gpu_s=round(tot_gpu, 2),
                max_cal_fanout=out["max_cal_fanout_N32"],
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
