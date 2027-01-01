#!/usr/bin/env python3
"""Origin165 production gate (R08 G1-G7 + G5d), applied at C08 (G6 pending) and C09 (lower only, never raise).

Retains every Origin164 R08 threshold verbatim without loosening:
  - reuse165: G1, G2, G4, G5, G5d, G7
  - V2eb_rep16_165: G1, G2, G3, G6, G7
  - V5eb_rep16_165 (primary bundle): G1, G2, G3, G4, G5, G5d, G6, G7
Usage: gate165.py c08 | c09
"""

import json
import sys

import common165 as C
import engine165 as E

TH = dict(
    g3_N32_upper_max=0.0,
    g3_N128_upper_max=0.002,
    g3_family_max=0.002,
    g5_macro_lower_min=1.00,
    g5_per_lane_min=0.95,
    g5_large12_n128_min=1.00,
    g5d_pool_cap_mib_max=32.0,
    g5d_rss_drift_mib_max=16.0,
    g6_entry_ratio_max=0.50,
    g6_score_min=0.50,
    g6_lower_min=0.45,
    g6_lane_floor=0.40,
    g6_lane_upper_floor=0.50,
)
APPLIES = dict(
    reuse165=("G1", "G2", "G4", "G5", "G5d", "G7"),
    V2eb_rep16_165=("G1", "G2", "G3", "G6", "G7"),
    V5eb_rep16_165=("G1", "G2", "G3", "G4", "G5", "G5d", "G6", "G7"),
)
GAMES_KEY = dict(
    V2eb_rep16_165="V2eb_rep16_165_vs_V2_rep16_165_23",
    V5eb_rep16_165="V5eb_rep16_165_vs_V2_frozen32_23",
)
TIMING_KEY = dict(
    reuse165="reuse_process",
    V5eb_rep16_165="v5eb_process",
)
SUBJECT_DESC = dict(
    reuse165="QUARTZ163_TT_REUSE=1 (capped 32 MiB/thread cross-TypeId pool + tri-state rollback) in mcts_demo165",
    V2eb_rep16_165="QUARTZ161_V2=1 + QUARTZ162_TIE=eb on REPAIR16_165 (23 lanes)",
    V5eb_rep16_165="QUARTZ165_V5_EB=1 (V2 + capped 32 MiB/thread reuse164 + Tie162::Eb + tri-state rollback) on REPAIR16_165 (23 lanes)",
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
    build = C.read(E.RUN / "native165" / "BUILD165_C08.json")
    c02 = C.read(C.D / "C02_CHECK.json")
    c04 = C.read(C.D / "C04_CHECK.json")
    tm = C.read(E.RUN / "timing165" / "TIMING165.json")
    rg = C.read(E.RUN / "regime165" / "REGIME165.json")
    sa = C.read(E.RUN / "timing165" / "TT_SERVER_AUDIT165.json")
    ev = C.read(E.RUN / "learning165" / "EVAL165_SUMMARY.json")
    sel = C.read(E.RUN / "learning165" / "SELECTION165.json")
    ab_ev = C.read(E.RUN / "learning165" / "ABINITIO_EVAL165.json")
    games_path = E.RUN / "games165" / "GAMES165.json"
    games = (
        C.read(games_path)["panels"] if stage == "C09" and games_path.exists() else {}
    )

    g1 = bool(
        build["build_exit"] == 0
        and build["test_exit"] == 0
        and build["tests"]["failed"] == 0
        and build["tests"]["passed"] >= 863
        and build["head_published"]
        and build["bit_identical_to_c02"]
    )
    g2 = bool(
        c02["pass"]
        and all(v == 0 for v in c02["mismatches"].values())
        and tm["total_value_identical_mismatches"] == 0
        and sel["identity_E4"]["mismatches"] == 0
        and sel["identity_E4"]["decisions"] == 1165824
        and ev["frozen_identity_vs_origin162"]["mismatches"] == 0
        and ev["inherited_repair14_identity_vs_origin164"]["mismatches"] == 0
    )
    g4 = bool(rg["g4_pass"])
    g5d = bool(
        sa["g5d_server_audit_pass"]
        and sa["v5eb_stress"]["max_pool_mib"] <= TH["g5d_pool_cap_mib_max"]
        and sa["v5eb_stress"]["rss_drift_r20_to_end_mib"] <= TH["g5d_rss_drift_mib_max"]
        and sa["rollback0_control"]["max_pool_bytes"] == 0
        and c02["mismatches"]["I4"] == 0
        and c02["rollback_disabled_reuse_count"] == c02["totals"]["I4"]
        and c02["interleaved_cap4"]["within_cap"]
        and c02["interleaved_cap4"]["mismatches"] == 0
    )
    g7 = bool(
        c02["mismatches"]["I1"] == 0
        and c02["mismatches"]["I4"] == 0
        and c02["rollback_disabled_reuse_count"] == c02["totals"]["I4"]
        and c02["rollback_zero_pool_count"] == c02["totals"]["I4"]
    )

    g3_eb_ok, g3_eb_d = check_g3(
        ev["rules_repaired16_23"]["eb_vs_last_N32"],
        ev["rules_repaired16_23"]["eb_vs_last_N128"],
    )
    g3_b_ok, g3_b_d = check_g3(
        ev["rules_repaired16_23"]["repaired_eb_vs_frozen_last_N32"],
        ev["rules_repaired16_23"]["repaired_eb_vs_frozen_last_N128"],
    )
    g3_map = dict(V2eb_rep16_165=g3_eb_ok, V5eb_rep16_165=bool(g3_eb_ok and g3_b_ok))
    g3_det = dict(
        V2eb_rep16_165=g3_eb_d, V5eb_rep16_165=dict(bundle=g3_b_d, eb_rule=g3_eb_d)
    )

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
                V2_over_1_5=rg["over_1_5"]["V2"],
                V5eb_over_1_5=rg["over_1_5"]["V5_eb"],
                V5eb_over_3=rg["over_3"]["V5_eb"],
                queries=rg["queries"]["V5_eb"],
            )
        if "G5" in applies:
            g5_ok, g5_d = check_g5(tm, TIMING_KEY[s])
            crit["G5"] = g5_ok
            detail["G5"] = g5_d
        if "G5d" in applies:
            crit["G5d"] = g5d
            detail["G5d"] = dict(
                queries=sa["v5eb_stress"]["queries"],
                max_pool_mib=sa["v5eb_stress"]["max_pool_mib"],
                rss_drift_mib=sa["v5eb_stress"]["rss_drift_r20_to_end_mib"],
                rb0_max_pool_bytes=sa["rollback0_control"]["max_pool_bytes"],
                i4_mismatches=c02["mismatches"]["I4"],
                cap4_evicts=c02["interleaved_cap4"]["cap_evicts"],
            )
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
            c08_lvl = C.read(E.RUN / "deploy165" / "DEPLOY165_C08.json")["subjects"][s][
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

    stu_summary = {}
    for lane in E.lanes():
        can = sel["canonical"]["hybrid"][lane]["deploy"]
        stab = sel["stability"]["hybrid"]["20000"][lane]
        stu_summary[lane] = dict(
            canonical_arm=can["arm"],
            canonical_width=can["width"],
            seed_agreement_20k=stab["modal_width_agreement"],
        )

    ab_readiness = dict(
        scope="8-lane / 6-family 100% teacher-free (I9=0) ab-initio small-NN prototype (w8, w16); separate from 23-lane D3",
        level="D2",
        i9_passed=bool(c04["pass"]),
        w8_N32_g3_minus_g0=ab_ev["macro_diffs"]["w8_N32_g3_minus_g0"],
        w16_N32_g3_minus_g0=ab_ev["macro_diffs"]["w16_N32_g3_minus_g0"],
        fanout_N32_reduction=ab_ev["fanout_N32_reduction"],
        games_summary=(
            {
                k: dict(score=games[k]["score"], ci95=games[k]["ci95"])
                for k in (
                    "AbInitio_w8_G3_vs_Gen0_w8",
                    "AbInitio_w16_G3_vs_Gen0_w16",
                    "AbInitio_w8_G3_V5eb_vs_V2_frozen32",
                    "AbInitio_w16_G3_V5eb_vs_V2_frozen32",
                )
                if k in games
            }
            if stage == "C09"
            else "pending_C09"
        ),
    )

    value = dict(
        schema="origin165_deploy/v1",
        stage=stage,
        thresholds=TH,
        subjects=subjects,
        primary_bundle=subjects["V5eb_rep16_165"],
        abinitio_readiness=ab_readiness,
        build=build,
        students_b20000=stu_summary,
        producer_sha256=C.sha(__file__),
    )
    C.write(E.RUN / "deploy165" / "DEPLOY165.json", value)
    if stage == "C08":
        C.write(E.RUN / "deploy165" / "DEPLOY165_C08.json", value)
    print(
        "DEPLOY165",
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
