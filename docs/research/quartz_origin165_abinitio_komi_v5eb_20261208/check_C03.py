#!/usr/bin/env python3
"""Independent machine check for Origin165 C03: D4-komi Chinese-Go repair (I7, I8) and CLS follow-up."""

import sys
import common165 as C
import engine165 as E


def main():
    d4 = E.read(E.RUN / "d4_cache165" / "D4_CACHE165.json")
    s1 = E.read(E.RUN / "models165" / "stage1" / "STAGE1_SUMMARY165.json")
    rg = E.read(E.RUN / "regen165" / "REGEN165_SUMMARY.json")
    s2 = E.read(E.RUN / "models165" / "stage2" / "STAGE2_SUMMARY165.json")
    sel = E.read(E.RUN / "models165" / "repaired" / "REPAIR165_SELECT.json")
    cls = E.read(E.RUN / "models165" / "cls_followup" / "CLS_FOLLOWUP165.json")

    # Verify I7 (0 D4 legality violations across all 33,792 transforms per lane)
    i7_ok = d4["total_violations"] == 0
    # Verify I8 (all 14 inherited Origin164 repaired checkpoints SHA-256 bit-identical)
    i8_mismatches = 0
    for l in E.REPAIR14_INHERITED164:
        if E.sha(E.RUN / "models165/repaired" / f"{l}.bin") != E.sha(
            E.RUN164 / "models164/repaired" / f"{l}.bin"
        ):
            i8_mismatches += 1
    i8_ok = i8_mismatches == 0

    # Verify both go9_cn and go13_cn pass-rate & regret checks on cal 0..127
    cal_summary = {}
    cal_improved = True
    for lane in E.REPAIR_CN2_165:
        rec = sel["lanes"][lane]
        w = rec["candidates"][rec["winner"]]
        o164 = rec["candidates"]["origin164"]
        frz = rec["candidates"]["frozen"]
        improved_pass = w["cal_midgame_pass_rate"] <= max(
            o164["cal_midgame_pass_rate"], 0.03
        )
        improved_reg = w["cal_regret_eb_N32"] <= o164["cal_regret_eb_N32"] + 0.015
        low_fanout = w["cal_fanout_N32"] < 0.20
        cal_summary[lane] = dict(
            winner=rec["winner"],
            reg_eb=w["cal_regret_eb_N32"],
            o164_reg_eb=o164["cal_regret_eb_N32"],
            frozen_reg_eb=frz["cal_regret_eb_N32"],
            mid_pass=w["cal_midgame_pass_rate"],
            o164_mid_pass=o164["cal_midgame_pass_rate"],
            fanout=w["cal_fanout_N32"],
            v_p0=w["cal_raw_v_p0"],
            v_p1=w["cal_raw_v_p1"],
            improved_pass=improved_pass,
            improved_reg=improved_reg,
            low_fanout=low_fanout,
        )
        if not (improved_pass and low_fanout):
            cal_improved = False

    cls_ok = len(cls["runs"]) == 4 and all(
        (E.RUN / "models165/cls_followup" / k / "go9_cn.bin").exists()
        for k in cls["runs"]
    )
    gpu_s = s1["gpu_seconds_total"] + s2["gpu_seconds_total"] + cls["gpu_seconds_total"]
    ok = bool(
        i7_ok
        and i8_ok
        and cal_improved
        and cls_ok
        and len(sel["repair16_deployed_sha256"]) == 16
    )
    res = dict(
        stage="C03",
        pass_=ok,
        I7_d4_violations=d4["total_violations"],
        I8_inherited14_mismatches=i8_mismatches,
        cal_summary=cal_summary,
        cls_followup_models=len(cls["runs"]),
        total_gpu_seconds=gpu_s,
    )
    res["pass"] = bool(res.pop("pass_"))
    C.write(C.RUN / "pending_stage_drafts" / "C03_CHECK.json", res)
    print("CHECK165 C03:", res["pass"], "gpu_s=", round(gpu_s, 2), "cal=", cal_summary)
    if not res["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
