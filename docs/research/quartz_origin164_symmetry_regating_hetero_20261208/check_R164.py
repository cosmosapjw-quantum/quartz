#!/usr/bin/env python3
"""Independent machine checks for Origin164 design stages R01-R10.

Recomputes every numerical claim from raw probe files and verifies stage artifacts,
candidate lineage (N163-*), historical reserves, and frozen pre-registration before publication.
Usage: check_R164.py [R01|...|R10|all]
"""

import json
import sys
from pathlib import Path

import common164 as C
import engine164 as E

D = C.D
DR = C.RUN / "pending_stage_drafts"
P163 = C.P163


def stage_text(stage):
    p = D / f"{stage}.md"
    return (p if p.exists() else DR / f"{stage}.md").read_text()


def check_common(stage):
    txt = stage_text(stage)
    cand = (
        json.loads((DR / f"cand_{stage}.json").read_text())
        if (DR / f"cand_{stage}.json").exists()
        else C.read(D / "CANDIDATES164.json")[stage]
    )
    parent = C.read(P163 / "MATHHARNESS163.json")["candidates"]
    lineage_ok = bool(cand.get("lineage")) and all(k in parent for k in cand["lineage"])
    sections_ok = all(s in txt for s in C.JUDGMENT_SECTIONS)
    reserves_ok = bool(cand.get("reserves"))
    return dict(lineage_ok=lineage_ok, sections_ok=sections_ok, reserves_ok=reserves_ok)


def check_r01():
    base = check_common("R01")
    raw = E.read(E.RUN / "probe164" / "UNREPAIRED_DIAG164.json")
    lanes = raw["lanes"]
    omok_m0 = lanes["gomoku15_omok"]["train"]["p0"]["v_pred_mean"]
    omok_sat = lanes["gomoku15_omok"]["train"]["order_params"]["sat95_max"]
    renju_m0 = lanes["gomoku15_renju"]["train"]["p0"]["v_pred_mean"]
    trig = raw["triggered_lanes"]
    ok = (
        all(base.values())
        and len(lanes) == 15
        and set(trig) == set(E.REPAIR8_164)
        and omok_m0 < -0.99
        and omok_sat > 0.99
        and renju_m0 < -0.95
    )
    return dict(
        stage="R01",
        pass_=ok,
        unrepaired_audited=len(lanes),
        triggered_count=len(trig),
        omok_m0=omok_m0,
        omok_sat95=omok_sat,
        renju_m0=renju_m0,
        source_sha256=E.sha(E.RUN / "probe164" / "UNREPAIRED_DIAG164.json"),
        **base,
    )


def check_r02():
    base = check_common("R02")
    raw = E.read(E.RUN / "probe164" / "SYMMETRY_CHECK164.json")
    lanes = raw["lanes"]
    max_err = max(
        max(v["train_max_int_err"], v["cal_max_int_err"]) for v in lanes.values()
    )
    max_rt = max(v["roundtrip_max_err"] for v in lanes.values())
    omok_forb = lanes["gomoku15_omok"]["twin_forbidden_rows"]
    renju_forb = lanes["gomoku15_renju"]["twin_forbidden_rows"]
    g7_err = lanes["gomoku7"]["train_max_int_err"]
    ok = (
        all(base.values())
        and set(lanes.keys()) == set(E.REPAIR8_164)
        and max_err < 1e-5
        and max_rt < 1e-5
        and omok_forb > 100
        and renju_forb > 100
        and g7_err < 1e-5
    )
    return dict(
        stage="R02",
        pass_=ok,
        lanes_checked=len(lanes),
        max_int_err=max_err,
        max_roundtrip_err=max_rt,
        omok_forb_rows=omok_forb,
        renju_forb_rows=renju_forb,
        gomoku7_err=g7_err,
        source_sha256=E.sha(E.RUN / "probe164" / "SYMMETRY_CHECK164.json"),
        **base,
    )


def check_r03():
    base = check_common("R03")
    raw = E.read(E.RUN / "probe164" / "TT_LIFECYCLE_MODEL164.json")
    ok = (
        all(base.values())
        and raw["parent_handles_explicit_zero_rollback"] is False
        and raw["covers_full_active_single_tt"] is True
        and raw["proposed_per_thread_cap_mib"] == 32.0
        and raw["multi_thread_scaling"]["T24"]["reduction_factor"] > 20.0
    )
    return dict(
        stage="R03",
        pass_=ok,
        parent_zero_override=raw["parent_handles_explicit_zero_rollback"],
        active_tt_mib=raw["single_tt_active_init_mib"],
        t24_reduction=raw["multi_thread_scaling"]["T24"]["reduction_factor"],
        source_sha256=E.sha(E.RUN / "probe164" / "TT_LIFECYCLE_MODEL164.json"),
        **base,
    )


def check_r04():
    base = check_common("R04")
    raw = E.read(E.RUN / "probe164" / "PRECISION_EB_CAL164.json")
    sel = raw["selected_universal"]
    ok = (
        all(base.values())
        and raw["split"] == "cal0_127_only_zero_test_access"
        and raw["lanes_evaluated"] == 23
        and sel["delta_vs_last"] < 0.0
        and sel["flips_vs_hybrid"] >= 5
    )
    return dict(
        stage="R04",
        pass_=ok,
        selected_kappa0=sel["kappa0"],
        selected_c_prior=sel["c_prior"],
        cal_macro6_eb=sel["macro6"],
        cal_macro6_hybrid=raw["baselines"]["hybrid"]["macro6"],
        flips_vs_hybrid=sel["flips_vs_hybrid"],
        source_sha256=E.sha(E.RUN / "probe164" / "PRECISION_EB_CAL164.json"),
        **base,
    )


def check_r05():
    base = check_common("R05")
    raw = E.read(E.RUN / "probe164" / "CLS_DESIGN164.json")
    ok = (
        all(base.values())
        and raw["total_student_models"] == 144
        and len(raw["lanes"]) == 8
        and raw["lanes"]["gomoku15_omok"]["teacher_bias_floor_sq"] > 0.20
    )
    return dict(
        stage="R05",
        pass_=ok,
        total_student_models=raw["total_student_models"],
        omok_bias_sq=raw["lanes"]["gomoku15_omok"]["teacher_bias_floor_sq"],
        omok_kl_mean=raw["lanes"]["gomoku15_omok"]["kl_mean"],
        source_sha256=E.sha(E.RUN / "probe164" / "CLS_DESIGN164.json"),
        **base,
    )


def check_r06():
    base = check_common("R06")
    raw = E.read(E.RUN / "probe164" / "HETERO_INVENTORY164.json")
    all_smoke = all(v["smoke_ok"] for v in raw["engines"].values())
    ok = (
        all(base.values())
        and raw["engine_count"] == 8
        and set(raw["families_covered"]) == set(E.FAMILIES)
        and all_smoke
    )
    return dict(
        stage="R06",
        pass_=ok,
        engine_count=raw["engine_count"],
        families_covered=len(raw["families_covered"]),
        all_smoke_ok=all_smoke,
        source_sha256=E.sha(E.RUN / "probe164" / "HETERO_INVENTORY164.json"),
        **base,
    )


def check_r07():
    base = check_common("R07")
    txt = stage_text("R07")
    need = (
        "I1",
        "I2",
        "I3",
        "I4",
        "I5",
        "I6",
        "I7",
        "I8",
        "QUARTZ163_TT_REUSE=0",
        "0.50",
    )
    present = all(k in txt for k in need)
    src_ok = all((C.ROOT / p).is_file() for p in C.SOURCE_PATHS)
    return dict(
        stage="R07",
        pass_=all(base.values()) and present and src_ok,
        criteria_present=present,
        source_paths_exist=src_ok,
        **base,
    )


def check_r08():
    base = check_common("R08")
    txt = stage_text("R08")
    need = (
        "G1",
        "G2",
        "G3",
        "G4",
        "G5",
        "G5d",
        "G6",
        "G7",
        "32 MiB",
        "QUARTZ163_TT_REUSE=0",
        "never raised",
    )
    present = all(k.lower() in txt.lower() for k in need)
    return dict(
        stage="R08",
        pass_=all(base.values()) and present,
        criteria_present=present,
        **base,
    )


def check_r09():
    base = check_common("R09")
    conv163 = C.read(P163 / "CONVERGENCE163.json")
    lines163 = list(conv163["lines"].keys())
    txt = stage_text("R09")
    all_lines = all(k in txt for k in lines163)
    res_ok = all(
        s in txt for s in ("0.005", "5%", "0.025", "1,231", "at most one step")
    )
    return dict(
        stage="R09",
        pass_=all(base.values()) and all_lines and res_ok,
        lines_carried=len(lines163),
        all_lines_present=all_lines,
        resolution_ok=res_ok,
        **base,
    )


def check_r10():
    base = check_common("R10")
    pf = D / "PREDICTIONS164_FROZEN.json"
    if not pf.exists():
        pf = DR / "PREDICTIONS164_FROZEN.json"
    preds = E.read(pf)
    ids = [p["id"] for p in preds["predictions"]]
    txt = stage_text("R10")
    all_ids = all(pid in txt for pid in ids)
    no_c_stages = not (D / "C01.md").exists()
    ok = (
        all(base.values())
        and len(ids) == 14
        and len(set(ids)) == 14
        and all_ids
        and no_c_stages
    )
    return dict(
        stage="R10",
        pass_=ok,
        prediction_count=len(ids),
        all_ids_in_r10=all_ids,
        frozen_before_c01=no_c_stages,
        predictions_sha256=E.sha(pf),
        **base,
    )


CHECKS = dict(
    R01=check_r01,
    R02=check_r02,
    R03=check_r03,
    R04=check_r04,
    R05=check_r05,
    R06=check_r06,
    R07=check_r07,
    R08=check_r08,
    R09=check_r09,
    R10=check_r10,
)


def main():
    targets = (
        list(CHECKS.keys())
        if len(sys.argv) < 2 or sys.argv[1] == "all"
        else sys.argv[1:]
    )
    for st in targets:
        res = CHECKS[st]()
        res["pass"] = bool(res.pop("pass_"))
        res["checker_sha256"] = E.sha(__file__)
        E.write(DR / f"{st}_CHECK.json", res)
        print("CHECK164", st, "PASS" if res["pass"] else "FAIL", flush=True)
        if not res["pass"]:
            print(json.dumps(res, indent=2), flush=True)
            sys.exit(2)


if __name__ == "__main__":
    main()
