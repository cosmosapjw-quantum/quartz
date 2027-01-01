#!/usr/bin/env python3
"""C10: apply the R09 convergence rule mechanically per research line -> CONVERGENCE165.json.

Resolution r: typed regret 0.005, CPU 5%, game score 0.025.
At most one step toward converged per line per round; can fall back any number.
"""

import json

import common165 as C

STEP = ("exploring", "narrowing", "converging", "converged")


def label(
    previous,
    effect_bound,
    r,
    refuted_above_r,
    new_mechanism,
    open_start,
    open_end,
    engineering_only,
):
    if new_mechanism or refuted_above_r or len(open_end) > len(open_start):
        proposed, why = (
            "exploring",
            "new mechanism, refutation above r, or open set grew",
        )
    elif (
        effect_bound is not None
        and effect_bound < r
        and previous in ("converging", "converged")
    ):
        proposed, why = (
            "converged",
            "effect bound below r, nothing refuted or new, previous converging or converged",
        )
    elif (effect_bound is not None and effect_bound < 2 * r) or engineering_only:
        proposed, why = (
            "converging",
            "effect below 2r or engineering-only remainder; open set did not grow",
        )
    else:
        proposed, why = (
            "narrowing",
            (
                "open set shrank"
                if len(open_end) < len(open_start)
                else "open set unchanged, effect explained (minimal reading)"
            ),
        )
    if previous is None:
        return proposed, why
    i, j = STEP.index(previous), STEP.index(proposed)
    if j > i + 1:
        return STEP[i + 1], why + "; capped at one step"
    return proposed, why


def main():
    pred = C.read(C.D / "PREDICTIONS165.json")["predictions"]
    tm = C.read(C.RUN / "timing165/TIMING165.json")
    rg = C.read(C.RUN / "regime165/REGIME165.json")
    sa = C.read(C.RUN / "timing165/TT_SERVER_AUDIT165.json")
    ev = C.read(C.RUN / "learning165/EVAL165_SUMMARY.json")
    sel = C.read(C.RUN / "learning165/SELECTION165.json")
    ab = C.read(C.RUN / "learning165/ABINITIO_EVAL165.json")
    dep = C.read(C.RUN / "deploy165/DEPLOY165.json")
    games = C.read(C.RUN / "games165/GAMES165.json")["panels"]
    p164 = C.read(C.P164 / "CONVERGENCE164.json")["lines"]
    prev = {k: v["verdict"] for k, v in p164.items()}
    refuted = lambda keys: [k for k in keys if pred[k]["verdict"] == "refuted"]

    lines = {}

    lines["cost"] = dict(
        previous=prev["cost"],
        effect="value-identical micro-optimization remained stopped outside V5_eb bundling",
        effect_bound=0.0,
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=p164["cost"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["budget"] = dict(
        previous=prev["budget"],
        effect=dict(
            V2_over_1_5=rg["over_1_5"]["V2"],
            V5eb_over_1_5=rg["over_1_5"]["V5_eb"],
            V5eb_over_3=rg["over_3"]["V5_eb"],
            queries=rg["queries"]["V5_eb"],
        ),
        effect_bound=rg["over_1_5"]["V5_eb"] / rg["queries"]["V5_eb"],
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=p164["budget"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["students"] = dict(
        previous=prev["students"],
        effect=dict(
            frontier_untouched=True,
            E4_mismatches=sel["identity_E4"]["mismatches"],
            lanes_below_32_20k_hybrid=sel["summary"]["hybrid"]["20000"][
                "lanes_below_32_canonical"
            ],
        ),
        effect_bound=0.0,
        r=0.005,
        refuted=[],
        new_mechanism=None,
        open_start=p164["students"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["entry"] = dict(
        previous=prev["entry"],
        effect=dict(
            reuse_macro_N32=tm["ratios"]["reuse_process_N32"]["ratio"],
            reuse_macro_N128=tm["ratios"]["reuse_process_N128"]["ratio"],
            v5eb_macro_N32=tm["ratios"]["v5eb_process_N32"]["ratio"],
            v5eb_macro_N128=tm["ratios"]["v5eb_process_N128"]["ratio"],
            v5eb_large12_N128=tm["subsets"]["v5eb_process"]["N128"]["large12_geomean"],
            g5d_max_pool_mib=sa["v5eb_stress"]["max_pool_mib"],
            g5d_rss_drift_mib=sa["v5eb_stress"]["rss_drift_r20_to_end_mib"],
            g5d_rb0_pool_bytes=sa["rollback0_control"]["max_pool_bytes"],
            reuse165_deploy_level=dep["subjects"]["reuse165"]["level"],
        ),
        effect_bound=0.0,
        r=0.05,
        refuted=refuted(("P5",)),
        new_mechanism=None,
        open_start=p164["entry"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["selection"] = dict(
        previous=prev["selection"],
        effect=dict(
            hybrid_20k_flip_rate=sel["summary"]["hybrid"]["20000"][
                "mean_width_flip_rate"
            ],
            hybrid_20k_100pct_lanes=sel["summary"]["hybrid"]["20000"][
                "lanes_100pct_width_stable"
            ],
            last_20k_flip_rate=sel["summary"]["last"]["20000"]["mean_width_flip_rate"],
            E4_mismatches=sel["identity_E4"]["mismatches"],
        ),
        effect_bound=sel["summary"]["hybrid"]["20000"]["mean_width_flip_rate"],
        r=0.01,
        refuted=refuted(("P11",)),
        new_mechanism=None,
        open_start=p164["selection"]["open_end"],
        open_end=["delta = 0.010 remains wide relative to small narrow-student gaps"],
        engineering_only=False,
    )

    lines["flat_prior"] = dict(
        previous=prev["flat_prior"],
        effect=dict(
            go9_cn_test_fanout=ev["repair_cn2_165"]["go9_cn"]["repaired_fanout_N32"],
            go13_cn_test_fanout=ev["repair_cn2_165"]["go13_cn"]["repaired_fanout_N32"],
            go9_cn_midgame_pass=ev["repair_cn2_165"]["go9_cn"][
                "repaired165_midgame_pass_top1"
            ],
            go13_cn_midgame_pass=ev["repair_cn2_165"]["go13_cn"][
                "repaired165_midgame_pass_top1"
            ],
            go9_cn_game_score=games["V5eb_rep16_165_vs_V2_frozen32_23"]["per_lane"][
                "go9_cn"
            ]["score"],
            go13_cn_game_score=games["V5eb_rep16_165_vs_V2_frozen32_23"]["per_lane"][
                "go13_cn"
            ]["score"],
            go13_jp_game_score=games["V5eb_rep16_165_vs_V2_frozen32_23"]["per_lane"][
                "go13_jp"
            ]["score"],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P3", "P4", "P10")),
        refuted_above_r=True,
        new_mechanism="D4-komi + STN pass barrier cured go9_cn (0.366->0.549) and cut go13_cn GNU Go midgame pass 14x (0.260->0.0188), but 13x13 Go (go13_cn=0.333, inherited unbarriered go13_jp=0.326 with 44.7% pass share) still failed G6",
        open_start=p164["flat_prior"]["open_end"],
        open_end=[
            "apply STN pass-stopping barrier to go13_jp and deepen tactical/value calibration on 13x13 Go (go13_cn, go13_jp)",
        ],
        engineering_only=False,
    )

    lines["decision_rule"] = dict(
        previous=prev["decision_rule"],
        effect=dict(
            repaired165_eb_vs_last_N32=ev["rules_repaired16_23"]["eb_vs_last_N32"][
                "value"
            ],
            repaired165_eb_vs_last_N128=ev["rules_repaired16_23"]["eb_vs_last_N128"][
                "value"
            ],
            games_V2eb_rep165_23=games["V2eb_rep16_165_vs_V2_rep16_165_23"]["score"],
            games_V2eb_lane_mean=games["V2eb_rep16_165_vs_V2_rep16_165_23"][
                "lane_mean_score"
            ],
            games_V2eb_failures=games["V2eb_rep16_165_vs_V2_rep16_165_23"][
                "g6_per_lane_failures"
            ],
        ),
        effect_bound=abs(games["V2eb_rep16_165_vs_V2_rep16_165_23"]["score"] - 0.50),
        r=0.025,
        refuted=refuted(("P6",)),
        refuted_above_r=False,
        new_mechanism=None,
        open_start=p164["decision_rule"]["open_end"],
        open_end=[
            "re-confirm V2eb_rep16 and V5eb_rep165 23-lane games once 13x13 Go checkpoints are repaired under quiet load",
        ],
        engineering_only=False,
    )

    lines["deployment"] = dict(
        previous=prev["deployment"],
        effect=dict(
            reuse165_level=dep["subjects"]["reuse165"]["level"],
            V2eb_rep16_165_level=dep["subjects"]["V2eb_rep16_165"]["level"],
            V5eb_rep16_165_level=dep["subjects"]["V5eb_rep16_165"]["level"],
            low_load_max_entry=C.read(C.RUN / "games165/GAMES165.json")[
                "max_baseline_entry_ratio_primary"
            ],
            V5eb_23_score=games["V5eb_rep16_165_vs_V2_frozen32_23"]["score"],
            V5eb_23_failures=games["V5eb_rep16_165_vs_V2_frozen32_23"][
                "g6_per_lane_failures"
            ],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P12", "P13", "P14")),
        refuted_above_r=True,
        new_mechanism="reuse165 holds D3 and V5eb_rep16_165 lifted go9_cn to 0.549 (21/23 pass, 0.5941 macro), leaving 13x13 Go (go13_cn, inherited go13_jp) as the only 2 G6 blockers",
        open_start=p164["deployment"]["open_end"],
        open_end=[
            "repair 13x13 Go (go13_cn, go13_jp) with STN pass barrier + extended tactical search and close 23/23 D3 for V5_eb",
        ],
        engineering_only=False,
    )

    lines["abinitio_small_nn"] = dict(
        previous=None,
        effect=dict(
            i9_zero_teacher=True,
            w8_N32_g3_minus_g0=ab["macro_diffs"]["w8_N32_g3_minus_g0"]["value"],
            w16_N32_g3_minus_g0=ab["macro_diffs"]["w16_N32_g3_minus_g0"]["value"],
            fanout_cut_w8=ab["fanout_N32_reduction"]["w8"]["reduction_factor"],
            fanout_cut_w16=ab["fanout_N32_reduction"]["w16"]["reduction_factor"],
            games_w8_vs_Gen0=games["AbInitio_w8_G3_vs_Gen0_w8"]["score"],
            games_w16_vs_Gen0=games["AbInitio_w16_G3_vs_Gen0_w16"]["score"],
            games_w8_vs_w32=games["AbInitio_w8_G3_V5eb_vs_V2_frozen32"]["score"],
            games_w16_vs_w32=games["AbInitio_w16_G3_V5eb_vs_V2_frozen32"]["score"],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P7", "P8", "P9")),
        refuted_above_r=False,
        new_mechanism="100% teacher-free (I9=0) ab-initio w8/w16 self-play beat width-32 V2_frozen32 across 6 families (0.635/0.672, winning 6/8 lanes incl. gomoku7 1.000, omok 0.979, connect4 0.917, hex5 0.771, chess 0.609) and reached 0.344 vs 8 external engines, while isolating Go unbarriered pass collapse (go9_cn/go9_jp) as the clear Origin166 target",
        open_start=[],
        open_end=[
            "inject STN midgame pass-stopping barrier into teacher-free ab-initio Go self-play and scale Gen 3 -> Gen 6+ across all 23 lanes",
        ],
        engineering_only=False,
    )

    for name, l in lines.items():
        above = l.get("refuted_above_r", bool(l["refuted"]))
        l["verdict"], l["reason"] = label(
            l["previous"],
            l["effect_bound"],
            l["r"] or 1.0,
            above,
            l["new_mechanism"],
            l["open_start"],
            l["open_end"],
            l["engineering_only"],
        )
    lines["P2"] = dict(
        status="unresolved; not promoted; outside the rule (separate gate)",
        verdict="outside",
    )

    deploy_lines = (
        "decision_rule",
        "entry",
        "budget",
        "deployment",
        "students",
        "selection",
    )
    exploring = [k for k, l in lines.items() if l["verdict"] == "exploring"]
    verdict = (
        "converging"
        if not exploring
        and all(
            lines[k]["verdict"] in ("converging", "converged") for k in deploy_lines
        )
        else "more focused work needed"
    )
    to_move = {
        "flat_prior": "apply STN pass-stopping barrier + D4-komi deeper tactical targets to 13x13 Go (go13_cn, go13_jp) so all 16 repaired lanes pass G6",
        "deployment": "re-gate V5eb_rep16 with repaired go13_cn/go13_jp under quiet low-load G6 to achieve 23/23 D3 without loosening any threshold",
        "abinitio_small_nn": "add STN pass-stopping barrier to teacher-free ab-initio Go self-play and scale Gen 4..6 across all 23 lanes using full RTX 3070 + 24T CPU throughput",
    }
    p_counts = C.read(C.D / "PREDICTIONS165.json")["counts"]
    value = dict(
        schema="origin165_convergence/v1",
        rule="R09",
        lines=lines,
        round_verdict=verdict,
        exploring_lines=exploring,
        measurement_to_move={k: to_move[k] for k in exploring if k in to_move},
        predictions=dict(
            held=p_counts["held"],
            tested=p_counts["held"] + p_counts["refuted"],
            untested=p_counts["untested"],
            surprise_rate=p_counts["surprise_rate"],
        ),
        games={
            k: dict(
                score=v["score"], ci95=v["ci95"], failures=v["g6_per_lane_failures"]
            )
            for k, v in games.items()
        },
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "CONVERGENCE165.json", value)
    print(
        "CONVERGENCE165",
        verdict,
        json.dumps({k: l["verdict"] for k, l in lines.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
