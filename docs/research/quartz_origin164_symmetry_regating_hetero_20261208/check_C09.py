#!/usr/bin/env python3
"""Independent verification of Origin164 C09 (low-load 23-lane + small-NN games, segregated external matches, G6 update)."""

import gzip
import json
import sys

import common164 as C
import engine164 as E


def main():
    g = C.read(E.RUN / "games164" / "GAMES164.json")
    ext_p = C.read(E.RUN / "external164" / "HETERO_PROBE164.json")
    ext_g = C.read(E.RUN / "external164" / "HETERO_GAMES164.json")
    imp_e = C.read(E.RUN / "learning164" / "IMPACT_EVAL164.json")
    dep8 = C.read(E.RUN / "deploy164" / "DEPLOY164_C08.json")
    dep9 = C.read(E.RUN / "deploy164" / "DEPLOY164.json")
    problems = []

    max_entry_raw = 0.0
    total_games = 0
    for lane in E.lanes():
        with gzip.open(E.RUN / "games164" / f"{lane}.json.gz", "rt") as f:
            d = json.load(f)
        # 3 panels x 96 = 288 on non-REPAIR8_164; + 2 widths x 48 = 96 -> 384 on REPAIR8_164
        want_n = 384 if lane in E.REPAIR8_164 else 288
        if len(d["records"]) != want_n:
            problems.append(f"{lane}:game_count({len(d['records'])}!={want_n})")
        total_games += len(d["records"])
        max_entry_raw = max(max_entry_raw, d["max_baseline_entry_ratio"])

    if (
        not ext_g.get("diagnostic_only")
        or len(ext_g.get("engines_used", [])) != 8
        or len(ext_g.get("families_covered", [])) != 6
    ):
        problems.append("external_games_coverage_or_segregation")

    # C09 monotonicity: no level raised relative to C08
    order = ("D0", "D1", "D2", "D3")
    for s in dep8["subjects"]:
        l8 = dep8["subjects"][s]["level"]
        l9 = dep9["subjects"][s]["level"]
        if order.index(l9) > order.index(l8):
            problems.append(f"{s}:level_raised({l8}->{l9})")

    p = g["panels"]
    p1c_d = g["p1c_detail"]
    p1c = bool(
        p1c_d["gomoku15_omok_score"] is not None
        and p1c_d["gomoku15_omok_score"] > 0.50
        and p1c_d["go9_jp_score"] is not None
        and p1c_d["go9_jp_score"] > 0.50
        and p1c_d["repair8_164_lane_mean"] is not None
        and p1c_d["repair8_164_lane_mean"] > 0.55
        and len(p1c_d["repair8_164_g6_failures"]) == 0
    )
    p2a = bool(max_entry_raw < 0.50 and g["low_load_valid_all"])
    v4 = p["V4_rep16_vs_V2_frozen32_23"]
    v2h = p["V2hybrid_rep16_vs_V2_rep16_23"]
    v2eb = p["V2eb_rep16_vs_V2_rep16_23"]
    p2b = bool(
        v4["score"] >= 0.50
        and v4["ci95"][0] >= 0.45
        and len(v4["g6_per_lane_failures"]) == 0
    )
    p2c = bool(
        v2h["score"] >= 0.50
        and v2h["ci95"][0] >= 0.45
        and len(v2h["g6_per_lane_failures"]) == 0
    )
    p4b = bool(
        v2eb["score"] >= 0.50
        and v2eb["ci95"][0] >= 0.45
        and len(v2eb["g6_per_lane_failures"]) == 0
    )

    agg = imp_e["aggregate"]
    p5a = bool(
        agg["repaired_evb_w8"]["mean_ce_vs_repaired_prior"]
        < agg["frozen_teacher_w8"]["mean_ce_vs_repaired_prior"]
        and agg["repaired_evb_w16"]["mean_ce_vs_repaired_prior"]
        < agg["frozen_teacher_w16"]["mean_ce_vs_repaired_prior"]
        and agg["repaired_evb_w8"]["mean_parity_bias_l1"]
        < agg["frozen_teacher_w8"]["mean_parity_bias_l1"]
        and agg["repaired_evb_w16"]["mean_parity_bias_l1"]
        < agg["frozen_teacher_w16"]["mean_parity_bias_l1"]
        and g["p5a_games"]["w8_lane_mean"] is not None
        and g["p5a_games"]["w8_lane_mean"] > 0.55
        and g["p5a_games"]["w16_lane_mean"] is not None
        and g["p5a_games"]["w16_lane_mean"] > 0.55
    )
    p6a = bool(
        ext_p["diagnostic_only"]
        and ext_g["diagnostic_only"]
        and ext_p["aggregate"]["repaired_gain_V4_minus_V2"] >= 0.0
        and ext_g["aggregate"]["delta"] >= 0.0
    )

    out = dict(
        stage="C09",
        total_native_games=total_games,
        max_baseline_entry_ratio=max_entry_raw,
        low_load_valid_all=p2a,
        panel_scores={
            k: dict(
                score=v["score"],
                lane_mean=v["lane_mean_score"],
                ci95=v["ci95"],
                per_lane_failures=v["g6_per_lane_failures"],
            )
            for k, v in p.items()
        },
        p1c_detail=p1c_d,
        p5a_games=g["p5a_games"],
        external_games_segregated=dict(
            diagnostic_only=True,
            engines_used=ext_g["engines_used"],
            families_covered=ext_g["families_covered"],
            aggregate=ext_g["aggregate"],
        ),
        levels_c08={s: v["level"] for s, v in dep8["subjects"].items()},
        levels_c09={
            s: (v["level"], v["blockers"]) for s, v in dep9["subjects"].items()
        },
        predictions=dict(P1c=p1c, P2a=p2a, P2b=p2b, P2c=p2c, P4b=p4b, P5a=p5a, P6a=p6a),
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C09_CHECK.json", out)
    print(
        "C09_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                preds=out["predictions"],
                levels_c09=out["levels_c09"],
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
