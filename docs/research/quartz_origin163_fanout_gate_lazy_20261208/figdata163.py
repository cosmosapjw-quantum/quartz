#!/usr/bin/env python3
"""C10: compile compact figure plotting data (FIGDATA163.json) for all five Origin163 figures."""

import json

import common163 as C
import engine163 as E


def main():
    ev = C.read(C.RUN / "learning163/EVAL163_SUMMARY.json")
    tm = C.read(C.RUN / "timing163/TIMING163.json")
    rg = C.read(C.RUN / "regime163/REGIME163.json")
    sel = C.read(C.RUN / "learning163/SELECTION163.json")
    g = C.read(C.RUN / "games163/GAMES163.json")
    dep = C.read(C.RUN / "deploy163/DEPLOY163.json")
    pred = C.read(C.D / "PREDICTIONS163.json")
    conv = C.read(C.D / "CONVERGENCE163.json")
    judg = C.rows(C.D / "JUDGMENTS163.jsonl")
    own = (ev.get("segregated_own_evaluator_diagnostic") or {}).get("lanes", {})

    # Fig 1: REPAIR8 network repair (fan-out before/after, frozen-ref regret vs own-ref diag, V4_rep games)
    fig1 = []
    for l in E.REPAIR8:
        d = ev["repair8"][l]
        g_rep = g["panels"]["V4_rep_vs_V2_frozen32_repair8"]["per_lane"][l]
        g_fz = g["panels"]["V4_frozen_vs_V2_frozen32"]["per_lane"][l]
        fig1.append(
            dict(
                lane=l,
                frozen_fanout_N32=d["frozen_fanout_N32"],
                repaired_fanout_N32=d["repaired_fanout_N32"],
                frozen_ref_diff_N32=d["diff_hyb_N32"],
                own_ref_diag_diff_N32=own[l]["diff_N32"] if l in own else None,
                v4_rep_game_score=g_rep["score"],
                v4_rep_game_completed=g_rep["completed"],
                v4_frozen_game_score=g_fz["score"],
                v4_frozen_game_completed=g_fz["completed"],
                frozen_pass_top1=d["frozen_pass_top1"],
                repaired_pass_top1=d["repaired_pass_top1"],
            )
        )

    # Fig 2: Timing ablation (LARGE12 N=128 per-lane + 6-family macro N=32/N=128 + G4 overshoots)
    fig2_large12 = [
        dict(
            lane=l,
            lazy162=tm["per_lane"][l]["ratio_lazy162_process_N128"],
            lazypref=tm["per_lane"][l]["ratio_lazypref_process_N128"],
            reuse=tm["per_lane"][l]["ratio_reuse_process_N128"],
            v4=tm["per_lane"][l]["ratio_v4_process_N128"],
        )
        for l in E.LARGE12
    ]
    fig2_macro = {
        k: dict(
            N32=tm["ratios"][f"{k}_N32"]["ratio"],
            N32_ci=tm["ratios"][f"{k}_N32"]["ci95"],
            N128=tm["ratios"][f"{k}_N128"]["ratio"],
            N128_ci=tm["ratios"][f"{k}_N128"]["ci95"],
            large12_N128=tm["subsets"][k]["N128"]["large12_geomean"],
            small11_N32=tm["subsets"][k]["N32"]["small11_geomean"],
            small11_N128=tm["subsets"][k]["N128"]["small11_geomean"],
        )
        for k in ("lazy162_process", "lazypref_process", "reuse_process", "v4_process")
    }

    # Fig 3: Post-repair rules (6 families hybrid vs last, Item 4 q vs prior by family) + B=20,000 stability
    fig3 = dict(
        hybrid_vs_last_N32_families=ev["rules_repaired23"]["hybrid_vs_last_N32"][
            "families"
        ],
        hybrid_vs_last_N128_families=ev["rules_repaired23"]["hybrid_vs_last_N128"][
            "families"
        ],
        item4_by_family_N32=ev["item4_q_vs_prior_repaired23"][
            "conditional_by_family_N32"
        ],
        item4_uncond_N32=ev["item4_q_vs_prior_repaired23"][
            "unconditional_top1_contribution_N32"
        ]["families"],
        selection_summary=sel["summary"],
    )

    # Fig 4: Low-load games across all panels + Go13 pass shares + per-lane V4_rep scores + gate levels
    fig4 = dict(
        panels={
            k: dict(
                score=v["score"],
                ci95=v["ci95"],
                max_entry=v["max_baseline_entry_ratio"],
                failures=v["g6_per_lane_failures"],
            )
            for k, v in g["panels"].items()
        },
        v4_rep_23_per_lane={
            l: dict(
                score=v["score"],
                ci95=v["ci95"],
                wu95=v["wilson_u95"],
                completed=v["completed"],
                fail=v["g6_lane_fail"],
                repaired=(l in E.REPAIR8),
                base_entry=v["baseline_entry_ratio"],
            )
            for l, v in g["panels"]["V4_rep_vs_V2_frozen32_23"]["per_lane"].items()
        },
        go13_pass=g["p1c_go13_pass"],
        deploy_levels={
            s: dict(level=v["level"], blockers=v["blockers"])
            for s, v in dep["subjects"].items()
        },
    )

    # Fig 5: Stage judgments (R01-C10) + R09 convergence + prediction summary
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
        schema="origin163_figdata/v1",
        fig1_repair=fig1,
        fig2_timing=dict(large12_N128=fig2_large12, macro=fig2_macro, g4=rg["arms"]),
        fig3_rules_selection=fig3,
        fig4_games_gate=fig4,
        fig5_judgments=fig5,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "FIGDATA163.json", out)
    print(
        "FIGDATA163 written",
        len(fig1),
        "repair lanes,",
        len(judg),
        "judgments",
        flush=True,
    )


if __name__ == "__main__":
    main()
