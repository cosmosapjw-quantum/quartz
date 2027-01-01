#!/usr/bin/env python3
"""Independent verification of Origin165 C09 (low-load games, ab-initio games, 8-engine matches, final monotonic gate)."""

import json
import sys

import common165 as C
import engine165 as E


def main():
    gm = C.read(E.RUN / "games165" / "GAMES165.json")
    dep = C.read(E.RUN / "deploy165" / "DEPLOY165.json")
    dep8 = C.read(E.RUN / "deploy165" / "DEPLOY165_C08.json")
    ext = C.read(E.RUN / "external165" / "HETERO_GAMES165.json")
    problems = []

    if dep["stage"] != "C09":
        problems.append("deploy_stage")
    if gm["max_baseline_entry_ratio_primary"] >= 0.50:
        problems.append(f"low_load_breach:{gm['max_baseline_entry_ratio_primary']:.3f}")

    order = ("D0", "D1", "D2", "D3")
    for s, v in dep["subjects"].items():
        if order.index(v["level"]) > order.index(dep8["subjects"][s]["level"]):
            problems.append(f"non_monotonic:{s}")
        if "G6" in v["applies"] and v["criteria"]["G6"] is None:
            problems.append(f"G6_still_none:{s}")

    if (
        not ext.get("diagnostic_only")
        or len(ext.get("engines_used", [])) != 8
        or len(ext.get("families_covered", [])) != 6
    ):
        problems.append("external_games_coverage_or_segregation")

    p = gm["panels"]
    v5eb = p["V5eb_rep16_165_vs_V2_frozen32_23"]
    v2eb = p["V2eb_rep16_165_vs_V2_rep16_165_23"]
    go9 = v5eb["per_lane"]["go9_cn"]
    go13 = v5eb["per_lane"]["go13_cn"]
    p4 = bool(
        go9["score"] > 0.50
        and go13["score"] > 0.50
        and abs(go9["pass_share_candidate"] - go9["pass_share_baseline"]) <= 0.025
        and abs(go13["pass_share_candidate"] - go13["pass_share_baseline"]) <= 0.025
    )

    ab8_g0 = p["AbInitio_w8_G3_vs_Gen0_w8"]
    ab16_g0 = p["AbInitio_w16_G3_vs_Gen0_w16"]
    ab16_fz = p["AbInitio_w16_G3_V5eb_vs_V2_frozen32"]
    p9 = bool(
        ab8_g0["score"] >= 0.65
        and ab16_g0["score"] >= 0.65
        and ab16_fz["score"] >= 0.45
    )

    cls8 = p["SmallNN_evb_vs_frozen_w8"]["per_lane"]["go9_cn"]
    cls16 = p["SmallNN_evb_vs_frozen_w16"]["per_lane"]["go9_cn"]
    p10 = bool(cls8["score"] > 0.50 and cls16["score"] > 0.50)

    p13 = bool(
        dep["subjects"]["V5eb_rep16_165"]["level"] == "D3"
        and len(v5eb["g6_per_lane_failures"]) == 0
        and v5eb["score"] >= 0.58
        and dep["subjects"]["V2eb_rep16_165"]["level"] == "D3"
        and len(v2eb["g6_per_lane_failures"]) == 0
    )

    gg9 = ext["matches"]["gnugo__go9_cn"]
    gg13 = ext["matches"]["gnugo__go13_cn"]
    p14 = bool(
        len(ext["engines_used"]) == 8
        and len(ext["families_covered"]) == 6
        and gg9["V5eb_rep165"]["score"] >= gg9["V5eb_rep164"]["score"]
        and gg13["V5eb_rep165"]["score"] >= gg13["V5eb_rep164"]["score"]
        and gg9["V5eb_rep165"]["own_midgame_pass_rate"]
        <= gg9["V5eb_rep164"]["own_midgame_pass_rate"]
        and gg13["V5eb_rep165"]["own_midgame_pass_rate"]
        <= gg13["V5eb_rep164"]["own_midgame_pass_rate"]
        and len(ext["aggregate"]["abinitio_w16_families_with_points"]) >= 2
    )

    out = dict(
        stage="C09",
        max_baseline_entry_ratio_primary=gm["max_baseline_entry_ratio_primary"],
        levels={s: (v["level"], v["blockers"]) for s, v in dep["subjects"].items()},
        primary_scores=dict(
            V5eb_rep16_165_vs_V2_frozen32_23=dict(
                score=v5eb["score"],
                ci95=v5eb["ci95"],
                fails=v5eb["g6_per_lane_failures"],
            ),
            V2eb_rep16_165_vs_V2_rep16_165_23=dict(
                score=v2eb["score"],
                ci95=v2eb["ci95"],
                fails=v2eb["g6_per_lane_failures"],
            ),
        ),
        cn2_games=dict(go9_cn=go9, go13_cn=go13),
        abinitio_games=dict(
            w8_vs_Gen0=dict(score=ab8_g0["score"], ci95=ab8_g0["ci95"]),
            w16_vs_Gen0=dict(score=ab16_g0["score"], ci95=ab16_g0["ci95"]),
            w8_vs_frozen32=dict(
                score=p["AbInitio_w8_G3_V5eb_vs_V2_frozen32"]["score"],
                ci95=p["AbInitio_w8_G3_V5eb_vs_V2_frozen32"]["ci95"],
            ),
            w16_vs_frozen32=dict(score=ab16_fz["score"], ci95=ab16_fz["ci95"]),
        ),
        cls_go9_cn=dict(w8=cls8, w16=cls16),
        external_games_aggregate=ext["aggregate"],
        predictions=dict(P4=p4, P9=p9, P10=p10, P13=p13, P14=p14),
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C09_CHECK.json", out)
    print(
        "C09_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                levels=out["levels"],
                preds=out["predictions"],
                v5eb_23=round(v5eb["score"], 4),
                go9_cn=round(go9["score"], 4),
                go13_cn=round(go13["score"], 4),
                ab16_g0=round(ab16_g0["score"], 4),
                ab16_fz=round(ab16_fz["score"], 4),
                cls8=round(cls8["score"], 4),
                cls16=round(cls16["score"], 4),
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
