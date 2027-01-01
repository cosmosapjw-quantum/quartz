#!/usr/bin/env python3
"""C10: compile compact figure plotting data (FIGDATA165.json) for all five Origin165 figures."""

import json

import common165 as C
import engine165 as E


def main():
    ev = C.read(C.RUN / "learning165/EVAL165_SUMMARY.json")
    tm = C.read(C.RUN / "timing165/TIMING165.json")
    sa = C.read(C.RUN / "timing165/TT_SERVER_AUDIT165.json")
    ab_sp = C.read(C.RUN / "timing165/ABINITIO_SPEED165.json")
    ab_ev = C.read(C.RUN / "learning165/ABINITIO_EVAL165.json")
    g = C.read(C.RUN / "games165/GAMES165.json")
    ext_p = C.read(C.RUN / "external165/HETERO_PROBE165.json")
    ext_g = C.read(C.RUN / "external165/HETERO_GAMES165.json")
    dep = C.read(C.RUN / "deploy165/DEPLOY165.json")
    pred = C.read(C.D / "PREDICTIONS165.json")
    conv = C.read(C.D / "CONVERGENCE165.json")
    judg = C.rows(C.D / "JUDGMENTS165.jsonl")

    # Fig 1: Chinese-Go D4-komi repair (go9_cn, go13_cn) before (frozen/Origin164) vs after (Origin165)
    fig1 = {}
    for l in E.REPAIR_CN2_165:
        d = ev["repair_cn2_165"][l]
        gr = g["panels"]["V5eb_rep16_165_vs_V2_frozen32_23"]["per_lane"][l]
        gg = ext_g["matches"][f"gnugo__{l}"]
        fig1[l] = dict(
            frozen_fanout=d["frozen_fanout_N32"],
            rep164_fanout=d["repaired164_fanout_N32"],
            rep165_fanout=d["repaired_fanout_N32"],
            frozen_midpass=d["frozen_midgame_pass_top1"],
            rep164_midpass=d["repaired164_midgame_pass_top1"],
            rep165_midpass=d["repaired165_midgame_pass_top1"],
            frozen_v=(d["frozen_raw_v_p0"], d["frozen_raw_v_p1"]),
            rep164_v=(d["repaired164_raw_v_p0"], d["repaired164_raw_v_p1"]),
            rep165_v=(d["repaired_raw_v_p0"], d["repaired_raw_v_p1"]),
            regen512_v=(d["regen512_eq_v_p0"], d["regen512_eq_v_p1"]),
            gnugo_midpass_164=gg["V5eb_rep164"]["own_midgame_pass_rate"],
            gnugo_midpass_165=gg["V5eb_rep165"]["own_midgame_pass_rate"],
            game_score_165=gr["score"],
            game_score_164=(0.366 if l == "go9_cn" else 0.375),
        )

    # Fig 2: 100% Teacher-Free Ab-Initio Gen 0..3 convergence + exact external oracle rates
    fig2 = dict(
        trajectories=ab_ev["macro_trajectories"],
        frozen_w32_macro=ab_ev["frozen_w32_macro"],
        macro_diffs=ab_ev["macro_diffs"],
        fanout_reduction=ab_ev["fanout_N32_reduction"],
        per_lane_reg32={
            l: dict(
                w8_g0=ab_ev["per_lane"][l]["summary"]["w8_gen0"]["reg_eb_N32"],
                w8_g3=ab_ev["per_lane"][l]["summary"]["w8_gen3"]["reg_eb_N32"],
                w16_g0=ab_ev["per_lane"][l]["summary"]["w16_gen0"]["reg_eb_N32"],
                w16_g3=ab_ev["per_lane"][l]["summary"]["w16_gen3"]["reg_eb_N32"],
                w32_fz=ab_ev["per_lane"][l]["summary"]["frozen_w32"]["reg_eb_N32"],
                fo16_g0=ab_ev["per_lane"][l]["summary"]["w16_gen0"]["fanout_N32"],
                fo16_g3=ab_ev["per_lane"][l]["summary"]["w16_gen3"]["fanout_N32"],
            )
            for l in E.ABINITIO8_165
        },
        external_oracles=dict(
            tictactoe=ext_p["cells"]["open_spiel__tictactoe"],
            connect4=ext_p["cells"]["pons__gravity_connect4"],
            hex5=ext_p["cells"]["mohex__hex5"],
            gomoku7=ext_p["cells"]["nn7__gomoku7"],
        ),
    )

    # Fig 3: V5_eb G5d server trajectory, LARGE12 speedups, and P8 Amdahl-Roofline width velocity
    fig3 = dict(
        server_trajectory=sa["v5eb_stress"]["trajectory"],
        max_pool_mib=sa["v5eb_stress"]["max_pool_mib"],
        cap_mib=sa["v5eb_stress"]["cap_mib"],
        rss_drift_mib=sa["v5eb_stress"]["rss_drift_r20_to_end_mib"],
        rb0_pool_bytes=sa["rollback0_control"]["max_pool_bytes"],
        v5eb_N32=tm["ratios"]["v5eb_process_N32"]["ratio"],
        v5eb_N128=tm["ratios"]["v5eb_process_N128"]["ratio"],
        large12_N128=[
            dict(
                lane=l,
                reuse=tm["per_lane"][l]["ratio_reuse_process_N128"],
                v5eb=tm["per_lane"][l]["ratio_v5eb_process_N128"],
            )
            for l in E.LARGE12
        ],
        abinitio_speed=ab_sp["lanes"],
        abinitio_speed_summary=dict(
            macro_w8=ab_sp["macro_iter_ratio_w8_vs_w32"],
            macro_w16=ab_sp["macro_iter_ratio_w16_vs_w32"],
            action_w8=ab_sp["action_bound_iter_ratio_w8_vs_w32"],
            action_w16=ab_sp["action_bound_iter_ratio_w16_vs_w32"],
        ),
    )

    # Fig 4: 23-lane low-load games + Ab-Initio equal-CPU terminal matches vs Gen 0 and w32
    fig4 = dict(
        per_lane_23={
            l: dict(
                v5eb=g["panels"]["V5eb_rep16_165_vs_V2_frozen32_23"]["per_lane"][l][
                    "score"
                ],
                v5eb_fail=g["panels"]["V5eb_rep16_165_vs_V2_frozen32_23"]["per_lane"][
                    l
                ]["g6_lane_fail"],
                v2eb=g["panels"]["V2eb_rep16_165_vs_V2_rep16_165_23"]["per_lane"][l][
                    "score"
                ],
                v2eb_fail=g["panels"]["V2eb_rep16_165_vs_V2_rep16_165_23"]["per_lane"][
                    l
                ]["g6_lane_fail"],
            )
            for l in E.lanes()
        },
        macro_v5eb_23=g["panels"]["V5eb_rep16_165_vs_V2_frozen32_23"]["score"],
        macro_v2eb_23=g["panels"]["V2eb_rep16_165_vs_V2_rep16_165_23"]["score"],
        abinitio_matches={
            l: dict(
                w8_vs_g0=g["panels"]["AbInitio_w8_G3_vs_Gen0_w8"]["per_lane"][l][
                    "score"
                ],
                w16_vs_g0=g["panels"]["AbInitio_w16_G3_vs_Gen0_w16"]["per_lane"][l][
                    "score"
                ],
                w8_vs_w32=g["panels"]["AbInitio_w8_G3_V5eb_vs_V2_frozen32"]["per_lane"][
                    l
                ]["score"],
                w16_vs_w32=g["panels"]["AbInitio_w16_G3_V5eb_vs_V2_frozen32"][
                    "per_lane"
                ][l]["score"],
            )
            for l in E.ABINITIO8_165
        },
        abinitio_macros=dict(
            w8_g0=g["panels"]["AbInitio_w8_G3_vs_Gen0_w8"]["score"],
            w16_g0=g["panels"]["AbInitio_w16_G3_vs_Gen0_w16"]["score"],
            w8_w32=g["panels"]["AbInitio_w8_G3_V5eb_vs_V2_frozen32"]["score"],
            w16_w32=g["panels"]["AbInitio_w16_G3_V5eb_vs_V2_frozen32"]["score"],
        ),
        deploy_levels={
            s: dict(level=v["level"], blockers=v["blockers"])
            for s, v in dep["subjects"].items()
        },
    )

    # Fig 5: Segregated 8-engine matches + 15-prediction audit + R09 convergence & MathHarness165
    fig5 = dict(
        external_matches={
            k: dict(
                engine=v["engine"],
                lane=v["lane"],
                v2=v["V2_frozen"]["score"],
                v5eb=v["V5eb_rep165"]["score"],
                ab16=v["AbInitio_w16_G3"]["score"] if "AbInitio_w16_G3" in v else None,
            )
            for k, v in ext_g["matches"].items()
        },
        external_agg=ext_g["aggregate"],
        predictions_counts=pred["counts"],
        predictions_by_id={
            k: dict(verdict=v["verdict"], stage=v["stage"], topic=v["topic"])
            for k, v in pred["predictions"].items()
        },
        convergence_lines={
            k: dict(previous=v.get("previous"), verdict=v["verdict"])
            for k, v in conv["lines"].items()
        },
        round_verdict=conv["round_verdict"],
        judgments=judg,
    )

    out = dict(
        schema="origin165_figdata/v1",
        fig1_chinese_go=fig1,
        fig2_abinitio_convergence=fig2,
        fig3_v5eb_roofline=fig3,
        fig4_games23_abinitio=fig4,
        fig5_hetero8_convergence=fig5,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "FIGDATA165.json", out)
    print(
        "FIGDATA165 written",
        len(fig1),
        "CN2 lanes,",
        len(judg),
        "judgments",
        flush=True,
    )


if __name__ == "__main__":
    main()
