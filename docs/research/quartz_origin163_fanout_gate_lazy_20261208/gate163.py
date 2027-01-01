#!/usr/bin/env python3
"""Origin163 revised production gate (R08 G1-G7), applied at C08 (G6 pending) and C09 (lower only, never raise).

Revisions from Origin162 R08:
  G5: macro lower95 >= 1.00 (N=32,128) AND min_lane >= 0.95 (N=32,128) AND LARGE12 geomean >= 1.00 (N=128)
  G6: low-load protocol (baseline median entry < 0.50*budget in every lane) AND macro >= 0.50 (lb95 >= 0.45)
      AND 0 per-lane failures (no lane < 0.40 with max(boot_ci95_upper, wilson_95_upper) < 0.50)
Usage: gate163.py c08 | c09
"""

import json
import sys

import common163 as C
import engine163 as E

TH = dict(
    g3_N32_upper_max=0.0,
    g3_N128_upper_max=0.002,
    g3_family_max=0.002,
    g5_macro_lower_min=1.00,
    g5_per_lane_min=0.95,
    g5_large12_n128_min=1.00,
    g6_entry_ratio_max=0.50,
    g6_score_min=0.50,
    g6_lower_min=0.45,
    g6_lane_floor=0.40,
    g6_lane_upper_floor=0.50,
)
APPLIES = dict(
    lazy162=("G1", "G2", "G4", "G5", "G7"),
    lazypref=("G1", "G2", "G4", "G5", "G7"),
    reuse=("G1", "G2", "G4", "G5", "G7"),
    V2hybrid_frozen=("G1", "G2", "G3", "G6", "G7"),
    V2hybrid_repaired=("G1", "G2", "G3", "G6", "G7"),
    V3_frozen=("G1", "G2", "G3", "G4", "G5", "G6", "G7"),
    V4_frozen=("G1", "G2", "G3", "G4", "G5", "G6", "G7"),
    V4_repaired=("G1", "G2", "G3", "G4", "G5", "G6", "G7"),
)
GAMES_KEY = dict(
    V2hybrid_frozen="V2hybrid_vs_V2_frozen32",
    V2hybrid_repaired="V2hybrid_rep_vs_V2_rep_23",
    V3_frozen="V3_vs_V2_frozen32",
    V4_frozen="V4_frozen_vs_V2_frozen32",
    V4_repaired="V4_rep_vs_V2_frozen32_23",
)
TIMING_KEY = dict(
    lazy162="lazy162_process",
    lazypref="lazypref_process",
    reuse="reuse_process",
    V3_frozen="lazy162_process",
    V4_frozen="v4_process",
    V4_repaired="v4_process",
)
SUBJECT_DESC = dict(
    lazy162="QUARTZ162_LAZY_TT=1 with QUARTZ161_V2=1 (Origin162 lazy, re-gated under revised G5)",
    lazypref="QUARTZ162_LAZY_TT=1 + QUARTZ163_LAZY_PREFETCH=1 (prefetch-kept lazy)",
    reuse="QUARTZ163_TT_REUSE=1 (prefetch-kept lazy + thread-local bucket reuse)",
    V2hybrid_frozen="QUARTZ161_V2=1 + QUARTZ162_TIE=hybrid on frozen networks",
    V2hybrid_repaired="QUARTZ161_V2=1 + QUARTZ162_TIE=hybrid on repaired23 networks",
    V3_frozen="QUARTZ162_V3=1 (V2 + lazy162 + hybrid) on frozen networks (re-gated under revised G5/G6)",
    V4_frozen="QUARTZ163_V4=1 (V2 + reuse + hybrid) on frozen networks",
    V4_repaired="QUARTZ163_V4=1 (V2 + reuse + hybrid) on repaired23 networks",
)


def level(crit, applies, pending):
    vals = {g: crit.get(g) for g in applies}
    failed = sorted(g for g, v in vals.items() if v is False)
    if failed:
        return "D1", failed
    if all(v is True or (g == "G6" and pending) for g, v in vals.items()):
        return "D3", []
    if all(vals.get(g) is True for g in ("G1", "G2", "G7")) and (
        vals.get("G3") is True or vals.get("G5") is True
    ):
        return "D2", sorted(g for g, v in vals.items() if v is None)
    return "D1", sorted(g for g, v in vals.items() if v is None)


def check_g3(a32, a128):
    worst = max(max(a32["families"].values()), max(a128["families"].values()))
    ok = bool(
        a32["value"] < 0.0
        and a32["ci95"][1] < TH["g3_N32_upper_max"]
        and a128["ci95"][1] <= TH["g3_N128_upper_max"]
        and worst <= TH["g3_family_max"]
    )
    return ok, dict(
        N32=dict(value=a32["value"], ci95=a32["ci95"]),
        N128=dict(value=a128["value"], ci95=a128["ci95"]),
        worst_family_point=worst,
    )


def check_g5(tm, arm_key):
    r32, r128 = tm["ratios"][f"{arm_key}_N32"], tm["ratios"][f"{arm_key}_N128"]
    s32, s128 = tm["subsets"][arm_key]["N32"], tm["subsets"][arm_key]["N128"]
    macro_ok = bool(
        r32["ci95"][0] >= TH["g5_macro_lower_min"]
        and r128["ci95"][0] >= TH["g5_macro_lower_min"]
    )
    lane_ok = bool(
        s32["min_lane_ratio"] >= TH["g5_per_lane_min"]
        and s128["min_lane_ratio"] >= TH["g5_per_lane_min"]
    )
    large_ok = bool(s128["large12_geomean"] >= TH["g5_large12_n128_min"])
    return bool(macro_ok and lane_ok and large_ok), dict(
        macro_ok=macro_ok,
        per_lane_ok=lane_ok,
        large12_n128_ok=large_ok,
        N32_macro=dict(ratio=r32["ratio"], ci95=r32["ci95"]),
        N128_macro=dict(ratio=r128["ratio"], ci95=r128["ci95"]),
        N32_min_lane=(s32["min_lane"], s32["min_lane_ratio"]),
        N128_min_lane=(s128["min_lane"], s128["min_lane_ratio"]),
        N128_large12_geomean=s128["large12_geomean"],
        N32_small11_geomean=s32["small11_geomean"],
        N128_small11_geomean=s128["small11_geomean"],
        lanes_below_0_95_N32=s32["lanes_below_0_95"],
        lanes_below_0_95_N128=s128["lanes_below_0_95"],
    )


def evaluate(stage):
    build = C.read(E.RUN / "native163" / "BUILD163_C08.json")
    c02 = C.read(C.D / "C02_CHECK.json")
    tm = C.read(E.RUN / "timing163" / "TIMING163.json")
    rg = C.read(E.RUN / "regime163" / "REGIME163.json")
    ev = C.read(E.RUN / "learning163" / "EVAL163_SUMMARY.json")
    sel = C.read(E.RUN / "learning163" / "SELECTION163.json")
    games_path = E.RUN / "games163" / "GAMES163.json"
    games = (
        C.read(games_path)["panels"] if stage == "C09" and games_path.exists() else {}
    )

    g1 = bool(
        build["build_exit"] == 0
        and build["test_exit"] == 0
        and build["tests"]["failed"] == 0
        and build["head_published"]
        and build["bit_identical_to_c02"]
    )
    g2 = bool(
        c02["pass"]
        and tm["total_value_identical_mismatches"] == 0
        and sel["identity_E4"]["mismatches"] == 0
        and sel["identity_E4"]["decisions"] == 1165824
        and ev["frozen_identity_vs_origin162"]["mismatches"] == 0
    )
    g4 = bool(rg["g4_pass"])
    g7 = bool(c02["totals"]["I1"] == c02["totals"]["queries"])

    g3_map, g3_det = {}, {}
    g3_fz_ok, g3_fz_d = check_g3(
        ev["rules_frozen23"]["hybrid_vs_last_N32"],
        ev["rules_frozen23"]["hybrid_vs_last_N128"],
    )
    g3_rp_ok, g3_rp_d = check_g3(
        ev["rules_repaired23"]["hybrid_vs_last_N32"],
        ev["rules_repaired23"]["hybrid_vs_last_N128"],
    )
    g3_v4r_ok, g3_v4r_d = check_g3(
        ev["rules_repaired23"]["repaired_hybrid_vs_frozen_last_N32"],
        ev["rules_repaired23"]["repaired_hybrid_vs_frozen_last_N128"],
    )
    for k, ok, d in (
        ("V2hybrid_frozen", g3_fz_ok, g3_fz_d),
        ("V3_frozen", g3_fz_ok, g3_fz_d),
        ("V4_frozen", g3_fz_ok, g3_fz_d),
        ("V2hybrid_repaired", g3_rp_ok, g3_rp_d),
        ("V4_repaired", g3_v4r_ok, g3_v4r_d),
    ):
        g3_map[k], g3_det[k] = ok, d

    subjects = {}
    for s, applies in APPLIES.items():
        crit = dict(G1=g1, G2=g2, G7=g7)
        detail = {}
        if "G3" in applies:
            crit["G3"] = g3_map[s]
            detail["G3"] = g3_det[s]
        if "G4" in applies:
            crit["G4"] = g4
            detail["G4"] = dict(
                V2_over_1_5=rg["arms"]["V2"]["over_1_5"],
                V4_over_1_5=rg["arms"]["V4"]["over_1_5"],
                V4_over_3=rg["arms"]["V4"]["over_3"],
                queries=rg["arms"]["V4"]["queries"],
            )
        if "G5" in applies:
            g5_ok, g5_d = check_g5(tm, TIMING_KEY[s])
            crit["G5"] = g5_ok
            detail["G5"] = g5_d
        if "G6" in applies:
            gk = GAMES_KEY[s]
            g = games.get(gk)
            if g is None:
                crit["G6"] = None
            else:
                low_ok = bool(g["max_baseline_entry_ratio"] < TH["g6_entry_ratio_max"])
                mac_ok = bool(
                    g["score"] is not None
                    and g["score"] >= TH["g6_score_min"]
                    and g["ci95"][0] >= TH["g6_lower_min"]
                )
                lane_ok = len(g["g6_per_lane_failures"]) == 0
                crit["G6"] = bool(low_ok and mac_ok and lane_ok)
                detail["G6"] = dict(
                    panel=gk,
                    score=g["score"],
                    ci95=g["ci95"],
                    max_baseline_entry_ratio=g["max_baseline_entry_ratio"],
                    low_load_ok=low_ok,
                    macro_ok=mac_ok,
                    per_lane_ok=lane_ok,
                    per_lane_failures=g["g6_per_lane_failures"],
                )
        pending = stage == "C08" and s in GAMES_KEY
        lvl, blockers = level(crit, applies, pending)
        if stage == "C09" and s in GAMES_KEY:
            c08_lvl = C.read(E.RUN / "deploy163" / "DEPLOY163_C08.json")["subjects"][s][
                "level"
            ]
            order = ("D0", "D1", "D2", "D3")
            if order.index(lvl) > order.index(c08_lvl):
                lvl = c08_lvl
        subjects[s] = dict(
            subject=SUBJECT_DESC[s],
            applies=list(applies),
            criteria=crit,
            level=lvl,
            blockers=blockers,
            g6_pending=pending,
            detail=detail,
        )

    # Carry forward student status under B=20,000 (no new student training per NEXT163 §2.6)
    stu_summary = {}
    for lane in E.lanes():
        can = sel["canonical"]["hybrid"][lane]["deploy"]
        stab = sel["stability"]["hybrid"]["20000"][lane]
        stu_summary[lane] = dict(
            canonical_arm=can["arm"],
            canonical_width=can["width"],
            seed_agreement_20k=stab["modal_width_agreement"],
            note="no new student arms trained in Origin163 (NEXT163 item 6); B=20,000 stability recorded",
        )

    value = dict(
        schema="origin163_deploy/v1",
        stage=stage,
        thresholds=TH,
        subjects=subjects,
        primary_bundle=subjects["V4_repaired"],
        build=build,
        students_b20000=stu_summary,
        producer_sha256=C.sha(__file__),
    )
    C.write(E.RUN / "deploy163" / "DEPLOY163.json", value)
    if stage == "C08":
        C.write(E.RUN / "deploy163" / "DEPLOY163_C08.json", value)
    print(
        "DEPLOY163",
        stage,
        json.dumps({s: (v["level"], v["blockers"]) for s, v in subjects.items()}),
    )
    return value


if __name__ == "__main__":
    if sys.argv[1:] == ["c08"]:
        evaluate("C08")
    elif sys.argv[1:] == ["c09"]:
        evaluate("C09")
    else:
        raise SystemExit(__doc__)
