#!/usr/bin/env python3
"""Independent machine checks for Origin163 design stages R01-R10.

Recomputes every numerical claim from raw probe files and verifies stage artifacts,
candidate lineage, and frozen pre-registration before publication.
Usage: check_R163.py [R01|...|R10|all]
"""

import json
import math
import sys
from pathlib import Path

import common163 as C
import engine163 as E

D = C.D
DR = C.RUN / "pending_stage_drafts"
P162 = C.P162


def stage_text(stage):
    p = D / f"{stage}.md"
    return (p if p.exists() else DR / f"{stage}.md").read_text()


def check_common(stage):
    txt = stage_text(stage)
    cand = (
        json.loads((DR / f"cand_{stage}.json").read_text())
        if (DR / f"cand_{stage}.json").exists()
        else C.read(D / "CANDIDATES163.json")[stage]
    )
    parent = C.read(P162 / "MATHHARNESS162.json")["candidates"]
    lineage_ok = bool(cand.get("lineage")) and all(k in parent for k in cand["lineage"])
    sections_ok = all(s in txt for s in C.JUDGMENT_SECTIONS)
    reserves_ok = bool(cand.get("reserves"))
    return dict(lineage_ok=lineage_ok, sections_ok=sections_ok, reserves_ok=reserves_ok)


def check_r01():
    base = check_common("R01")
    raw = E.read(E.RUN / "probe163" / "PRIOR_DIAG163.json")
    lanes = raw["lanes"]
    zero_coll = all(
        lanes[l][sp][p]["x_collisions"] == 0
        for l in lanes
        for sp in ("train", "cal0_127")
        for p in ("p0", "p1")
    )
    full_rank = all(
        lanes[l]["train"][p]["x_centered_rank"] >= 255
        for l in lanes
        for p in ("p0", "p1")
    )
    go13_kr_pass = lanes["go13_kr"]["cal0_127"]["p1"]["pass_top1_share"]
    go9_jp_static = lanes["go9_jp"]["cal0_127"]["p0"]["static_logit_var_share"]
    wp_corr_13 = raw["weight_correlations"]["go13_cn__go13_jp__go13_kr"]["wp"][
        "corr_02"
    ]
    shared_inits = all(v["init_sha_equal"] for v in raw["weight_correlations"].values())
    ok = (
        all(base.values())
        and len(lanes) == 13
        and zero_coll
        and full_rank
        and shared_inits
        and go13_kr_pass > 0.30
        and go9_jp_static > 0.85
        and wp_corr_13 > 0.999
    )
    return dict(
        stage="R01",
        pass_=ok,
        lanes=len(lanes),
        zero_collisions=zero_coll,
        full_rank=full_rank,
        shared_inits=shared_inits,
        go13_kr_cal_p1_pass=go13_kr_pass,
        go9_jp_cal_p0_static=go9_jp_static,
        go13_wp_corr_cn_kr=wp_corr_13,
        source_sha256=E.sha(E.RUN / "probe163" / "PRIOR_DIAG163.json"),
        **base,
    )


def check_r02():
    base = check_common("R02")
    raw = E.read(E.RUN / "probe163" / "FLIP_CHECK163.json")
    lanes = raw["lanes"]
    max_int_err = max(
        max(v["train_max_int_err"], v["cal_max_int_err"]) for v in lanes.values()
    )
    max_rt_err = max(v["roundtrip_max_err"] for v in lanes.values())
    min_corr = min(v["cal_vc_qstar_corr"] for v in lanes.values())
    ceiling = raw["repair8_macro_v3h_N32_ceiling"]
    ok = (
        all(base.values())
        and set(lanes.keys()) == set(E.REPAIR8)
        and max_int_err < 1e-5
        and max_rt_err < 1e-5
        and min_corr > 0.60
        and 0.008 < ceiling < 0.011
    )
    return dict(
        stage="R02",
        pass_=ok,
        repair_lanes=len(lanes),
        max_int_err=max_int_err,
        max_roundtrip_err=max_rt_err,
        min_vc_qstar_corr=min_corr,
        repair8_macro_ceiling=ceiling,
        source_sha256=E.sha(E.RUN / "probe163" / "FLIP_CHECK163.json"),
        **base,
    )


def check_r03():
    base = check_common("R03")
    raw = E.read(E.RUN / "probe163" / "familyperf" / "FAMILYPERF163.json")
    profs = raw["profiles"]
    fams = {profs[l]["v2"]["family"] for l in profs}
    go19_v2_tt = profs["go19_cn"]["v2"]["groups"]["tt_get_or_create_pct"]
    go19_lz_tt = profs["go19_cn"]["lazy162"]["groups"]["tt_get_or_create_pct"]
    go5_n32_b = raw["timing162_decomposition"]["go5_cn"]["N32"]["buckets_median"]
    go5_n128_b = raw["timing162_decomposition"]["go5_cn"]["N128"]["buckets_median"]
    ok = (
        all(base.values())
        and fams == set(E.FAMILIES)
        and len(profs) == 7
        and go19_lz_tt > go19_v2_tt
        and go5_n32_b < 210
        and go5_n128_b > 250
    )
    return dict(
        stage="R03",
        pass_=ok,
        families_profiled=len(fams),
        lanes_profiled=len(profs),
        go19_v2_tt_pct=go19_v2_tt,
        go19_lz_tt_pct=go19_lz_tt,
        go5_n32_buckets=go5_n32_b,
        go5_n128_buckets=go5_n128_b,
        source_sha256=E.sha(E.RUN / "probe163" / "familyperf" / "FAMILYPERF163.json"),
        **base,
    )


def check_r04():
    base = check_common("R04")
    txt = stage_text("R04")
    need = (
        "I1",
        "I2",
        "I3",
        "I4",
        "I5",
        "I6",
        "I7",
        "QUARTZ163_LAZY_PREFETCH",
        "QUARTZ163_TT_REUSE",
        "QUARTZ163_V4",
        "SOURCE_ARENA_STILL_OWNED153",
    )
    present = all(k in txt for k in need)
    src_ok = all((C.ROOT / p).is_file() for p in C.SOURCE_PATHS)
    return dict(
        stage="R04",
        pass_=all(base.values()) and present and src_ok,
        criteria_present=present,
        source_paths_exist=src_ok,
        **base,
    )


def check_r05():
    base = check_common("R05")
    txt = stage_text("R05")
    need = (
        "E1",
        "E2",
        "E3",
        "E4",
        "Frontier",
        "overridden",
        "n* <= 1",
        "no lane-specific rule",
    )
    present = all(k in txt for k in need)
    return dict(
        stage="R05",
        pass_=all(base.values()) and present,
        endpoints_present=present,
        **base,
    )


def check_r06():
    base = check_common("R06")
    raw = E.read(E.RUN / "probe163" / "R06_SELECTION_PILOT163.json")
    se_ratio = raw["se_at_0_0125"]["B2000"] / raw["se_at_0_0125"]["B20000"]
    ok = (
        all(base.values())
        and raw["delta"] == 0.010
        and raw["alpha"] == 0.05
        and abs(se_ratio - math.sqrt(10.0)) < 1e-6
        and raw["cells_within_3se20k_of_holm"] < raw["cells_within_3se2k_of_holm"]
        and len(raw["per_lane"]) == 23
    )
    return dict(
        stage="R06",
        pass_=ok,
        se_reduction=se_ratio,
        near_3se2k=raw["cells_within_3se2k_of_holm"],
        near_3se20k=raw["cells_within_3se20k_of_holm"],
        source_sha256=E.sha(E.RUN / "probe163" / "R06_SELECTION_PILOT163.json"),
        **base,
    )


def check_r07():
    base = check_common("R07")
    txt = stage_text("R07")
    need = (
        "0.50",
        "M1",
        "M2",
        "M3",
        "M4",
        "M5",
        "go13_cn",
        "go13_kr",
        "workers 1",
        "workers 2",
    )
    present = all(k in txt for k in need)
    return dict(
        stage="R07",
        pass_=all(base.values()) and present,
        protocol_present=present,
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
        "G6",
        "G7",
        "0.95",
        "0.40",
        "0.50",
        "wilson",
        "LARGE12",
        "never raise",
    )
    present = all(k.lower() in txt.lower() for k in need)

    # Verify Wilson calculation claimed in R08 text (0/1, 3/59, 9/52, 36/96)
    def wilson_upper(pts, n, z=1.959963984540054):
        p = pts / n
        den = 1.0 + z * z / n
        return (
            p + z * z / (2 * n) + z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
        ) / den

    w01 = wilson_upper(0, 1)
    w359 = wilson_upper(3, 59)
    w952 = wilson_upper(9, 52)
    w3696 = wilson_upper(36, 96)
    wilson_ok = w01 > 0.79 and w359 < 0.15 and w952 < 0.31 and w3696 < 0.48
    return dict(
        stage="R08",
        pass_=all(base.values()) and present and wilson_ok,
        criteria_present=present,
        wilson_0_1=w01,
        wilson_3_59=w359,
        wilson_9_52=w952,
        wilson_36_96=w3696,
        **base,
    )


def check_r09():
    base = check_common("R09")
    conv162 = C.read(P162 / "CONVERGENCE162.json")
    lines162 = list(conv162["lines"].keys())
    txt = stage_text("R09")
    all_lines = all(k in txt for k in lines162)
    res_ok = all(s in txt for s in ("0.005", "5%", "0.025", "at most one step"))
    return dict(
        stage="R09",
        pass_=all(base.values()) and all_lines and res_ok,
        lines_carried=len(lines162),
        all_lines_present=all_lines,
        resolution_ok=res_ok,
        **base,
    )


def check_r10():
    base = check_common("R10")
    pf = D / "PREDICTIONS163_FROZEN.json"
    if not pf.exists():
        pf = DR / "PREDICTIONS163_FROZEN.json"
    preds = E.read(pf)
    ids = [p["id"] for p in preds["predictions"]]
    txt = stage_text("R10")
    all_ids = all(pid in txt for pid in ids)
    no_c_stages = not (D / "C01.md").exists()
    ok = (
        all(base.values())
        and len(ids) == 15
        and len(set(ids)) == 15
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
        print("CHECK163", st, "PASS" if res["pass"] else "FAIL", flush=True)
        if not res["pass"]:
            print(json.dumps(res, indent=2), flush=True)
            sys.exit(2)


if __name__ == "__main__":
    main()
