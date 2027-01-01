#!/usr/bin/env python3
"""C10: compile compact figure plotting data (FIGDATA164.json) for all five Origin164 figures."""

import json

import common164 as C
import engine164 as E


def main():
    ev = C.read(C.RUN / "learning164/EVAL164_SUMMARY.json")
    tm = C.read(C.RUN / "timing164/TIMING164.json")
    sa = C.read(C.RUN / "timing164/TT_SERVER_AUDIT164.json")
    imp = C.read(C.RUN / "learning164/IMPACT_EVAL164.json")
    g = C.read(C.RUN / "games164/GAMES164.json")
    ext_p = C.read(C.RUN / "external164/HETERO_PROBE164.json")
    ext_g = C.read(C.RUN / "external164/HETERO_GAMES164.json")
    dep = C.read(C.RUN / "deploy164/DEPLOY164.json")
    pred = C.read(C.D / "PREDICTIONS164.json")
    conv = C.read(C.D / "CONVERGENCE164.json")
    judg = C.rows(C.D / "JUDGMENTS164.jsonl")

    # Fig 1: REPAIR8_164 parity saturation cure, fan-out drop, and low-load V4_rep16 game score
    fig1 = []
    for l in E.REPAIR8_164:
        d = ev["repair8_164"][l]
        gr = g["panels"]["V4_rep16_vs_V2_frozen32_23"]["per_lane"][l]
        fig1.append(
            dict(
                lane=l,
                frozen_abs_v=max(abs(d["frozen_raw_v_p0"]), abs(d["frozen_raw_v_p1"])),
                repaired_abs_v=d["repaired_max_abs_parity_v"],
                frozen_fanout_N32=d["frozen_fanout_N32"],
                repaired_fanout_N32=d["repaired_fanout_N32"],
                v4_rep16_game_score=gr["score"],
                v4_rep16_g6_fail=gr["g6_lane_fail"],
                pass_cand=gr["pass_share_candidate"],
                pass_base=gr["pass_share_baseline"],
            )
        )

    # Fig 2: Capped TtPool164 G5d server trajectory + timing ratios (reuse164 / V5) across families
    fig2 = dict(
        server_trajectory=sa["v5_stress"]["trajectory"],
        max_pool_mib=sa["v5_stress"]["max_pool_mib"],
        cap_mib=sa["v5_stress"]["cap_mib"],
        rss_drift_mib=sa["v5_stress"]["rss_drift_r20_to_end_mib"],
        rb0_pool_bytes=sa["rollback0_control"]["max_pool_bytes"],
        reuse_N32_families=tm["ratios"]["reuse_process_N32"]["families"],
        reuse_N128_families=tm["ratios"]["reuse_process_N128"]["families"],
        v5_N32_families=tm["ratios"]["v5_process_N32"]["families"],
        v5_N128_families=tm["ratios"]["v5_process_N128"]["families"],
        large12_N128=[
            dict(
                lane=l,
                reuse=tm["per_lane"][l]["ratio_reuse_process_N128"],
                v5=tm["per_lane"][l]["ratio_v5_process_N128"],
            )
            for l in E.LARGE12
        ],
    )

    # Fig 3: CLS small-NN training impact (w8/w16 parity bias, fan-out, and terminal game scores)
    fig3 = dict(
        aggregate=imp["aggregate"],
        per_lane={
            l: dict(
                w8_bias_froz=imp["lanes"][l]["frozen_teacher_w8"][
                    "test_parity_bias_l1"
                ],
                w8_bias_evb=imp["lanes"][l]["repaired_evb_w8"]["test_parity_bias_l1"],
                w16_bias_froz=imp["lanes"][l]["frozen_teacher_w16"][
                    "test_parity_bias_l1"
                ],
                w16_bias_evb=imp["lanes"][l]["repaired_evb_w16"]["test_parity_bias_l1"],
                w8_fo_froz=imp["lanes"][l]["frozen_teacher_w8"]["test_fanout_N32"],
                w8_fo_evb=imp["lanes"][l]["repaired_evb_w8"]["test_fanout_N32"],
                w16_fo_froz=imp["lanes"][l]["frozen_teacher_w16"]["test_fanout_N32"],
                w16_fo_evb=imp["lanes"][l]["repaired_evb_w16"]["test_fanout_N32"],
                w8_game=g["panels"]["SmallNN_evb_vs_frozen_w8"]["per_lane"][l]["score"],
                w16_game=g["panels"]["SmallNN_evb_vs_frozen_w16"]["per_lane"][l][
                    "score"
                ],
            )
            for l in E.REPAIR8_164
        },
        w8_mean=g["p5a_games"]["w8_lane_mean"],
        w16_mean=g["p5a_games"]["w16_lane_mean"],
    )

    # Fig 4: 23-lane low-load games (V4_rep16 vs V2eb_rep16 vs V2hybrid_rep16) + segregated 8-engine external matches
    fig4 = dict(
        per_lane={
            l: dict(
                v4=g["panels"]["V4_rep16_vs_V2_frozen32_23"]["per_lane"][l]["score"],
                v4_fail=g["panels"]["V4_rep16_vs_V2_frozen32_23"]["per_lane"][l][
                    "g6_lane_fail"
                ],
                hyb=g["panels"]["V2hybrid_rep16_vs_V2_rep16_23"]["per_lane"][l][
                    "score"
                ],
                hyb_fail=g["panels"]["V2hybrid_rep16_vs_V2_rep16_23"]["per_lane"][l][
                    "g6_lane_fail"
                ],
                eb=g["panels"]["V2eb_rep16_vs_V2_rep16_23"]["per_lane"][l]["score"],
                eb_fail=g["panels"]["V2eb_rep16_vs_V2_rep16_23"]["per_lane"][l][
                    "g6_lane_fail"
                ],
                repaired16=(l in E.REPAIR16),
            )
            for l in E.lanes()
        },
        external_matches={
            k: dict(
                engine=v["engine"],
                lane=v["lane"],
                v2=v["V2_frozen"]["score"],
                v4=v["V4_rep16"]["score"],
            )
            for k, v in ext_g["matches"].items()
        },
        deploy_levels={
            s: dict(level=v["level"], blockers=v["blockers"])
            for s, v in dep["subjects"].items()
        },
    )

    # Fig 5: Stage judgments (R01-C10) + R09 convergence + 14-prediction audit
    fig5 = dict(
        judgments=judg,
        predictions_counts=pred["counts"],
        predictions_by_id={
            k: dict(verdict=v["verdict"], line=v["line"], stage=v["stage"])
            for k, v in pred["predictions"].items()
        },
        convergence_lines={
            k: dict(previous=v.get("previous"), verdict=v["verdict"])
            for k, v in conv["lines"].items()
        },
        round_verdict=conv["round_verdict"],
    )

    out = dict(
        schema="origin164_figdata/v1",
        fig1_repair=fig1,
        fig2_timing_g5d=fig2,
        fig3_cls_impact=fig3,
        fig4_games_hetero=fig4,
        fig5_judgments=fig5,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "FIGDATA164.json", out)
    print(
        "FIGDATA164 written",
        len(fig1),
        "repair lanes,",
        len(judg),
        "judgments",
        flush=True,
    )


if __name__ == "__main__":
    main()
