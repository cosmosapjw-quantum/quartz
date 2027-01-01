#!/usr/bin/env python3
"""C10: apply the R09 convergence rule mechanically per research line -> CONVERGENCE163.json.

Resolution r: typed regret 0.005, CPU 5%, game score 0.025.
At most one step toward converged per line per round; can fall back any number.
"""

import json

import common163 as C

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
    pred = C.read(C.D / "PREDICTIONS163.json")["predictions"]
    tm = C.read(C.RUN / "timing163/TIMING163.json")
    rg = C.read(C.RUN / "regime163/REGIME163.json")["arms"]
    ev = C.read(C.RUN / "learning163/EVAL163_SUMMARY.json")
    sel = C.read(C.RUN / "learning163/SELECTION163.json")
    dep = C.read(C.RUN / "deploy163/DEPLOY163.json")
    games = C.read(C.RUN / "games163/GAMES163.json")["panels"]
    p162 = C.read(C.P162 / "CONVERGENCE162.json")["lines"]
    prev = {k: v["verdict"] for k, v in p162.items()}
    refuted = lambda keys: [k for k in keys if pred[k]["verdict"] == "refuted"]

    lines = {}

    lines["cost"] = dict(
        previous=prev["cost"],
        effect="not worked on (NEXT163 item 6: stop value-identical micro-optimization other than item 3)",
        effect_bound=0.0,
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=p162["cost"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["budget"] = dict(
        previous=prev["budget"],
        effect=dict(
            V2_over_1_5=rg["V2"]["over_1_5"],
            V4_over_1_5=rg["V4"]["over_1_5"],
            V4_over_3=rg["V4"]["over_3"],
            queries=rg["V4"]["queries"],
        ),
        effect_bound=rg["V2"]["over_1_5"] / rg["V2"]["queries"],
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=p162["budget"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["students"] = dict(
        previous=prev["students"],
        effect=dict(
            new_student_arms="none (NEXT163 item 6)",
            E4_mismatches=sel["identity_E4"]["mismatches"],
            lanes_below_32_20k_hybrid=sel["summary"]["hybrid"]["20000"][
                "lanes_below_32_canonical"
            ],
        ),
        effect_bound=0.0,
        r=0.005,
        refuted=[],
        new_mechanism=None,
        open_start=p162["students"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["entry"] = dict(
        previous=prev["entry"],
        effect=dict(
            reuse_macro_N32=tm["ratios"]["reuse_process_N32"]["ratio"],
            reuse_macro_N128=tm["ratios"]["reuse_process_N128"]["ratio"],
            large12_N128_lazy162=tm["subsets"]["lazy162_process"]["N128"][
                "large12_geomean"
            ],
            large12_N128_lazypref=tm["subsets"]["lazypref_process"]["N128"][
                "large12_geomean"
            ],
            large12_N128_reuse=tm["subsets"]["reuse_process"]["N128"][
                "large12_geomean"
            ],
            reuse_min_lane_N128=(
                tm["subsets"]["reuse_process"]["N128"]["min_lane"],
                tm["subsets"]["reuse_process"]["N128"]["min_lane_ratio"],
            ),
            reuse_deploy_level=dep["subjects"]["reuse"]["level"],
        ),
        effect_bound=None,
        r=0.05,
        refuted=refuted(("P3a", "P3b", "P3c")),
        new_mechanism=None,
        open_start=p162["entry"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["selection"] = dict(
        previous=prev["selection"],
        effect=dict(
            hybrid_2k_flip_rate=sel["summary"]["hybrid"]["2000"][
                "mean_width_flip_rate"
            ],
            hybrid_20k_flip_rate=sel["summary"]["hybrid"]["20000"][
                "mean_width_flip_rate"
            ],
            hybrid_20k_100pct_lanes=sel["summary"]["hybrid"]["20000"][
                "lanes_100pct_width_stable"
            ],
            last_2k_flip_rate=sel["summary"]["last"]["2000"]["mean_width_flip_rate"],
            last_20k_flip_rate=sel["summary"]["last"]["20000"]["mean_width_flip_rate"],
        ),
        effect_bound=None,
        r=None,
        refuted=refuted(("P5a", "P5b")),
        new_mechanism=None,
        open_start=p162["selection"]["open_end"],
        open_end=["delta = 0.010 remains wide relative to small narrow-student gaps"],
        engineering_only=False,
    )

    lines["flat_prior"] = dict(
        previous=prev["flat_prior"],
        effect=dict(
            max_test_fanout_N32=ev["p1a_max_fanout_N32"],
            frozen_ref_macro_diff_N32=ev["repair_macro"]["N32"]["value"],
            frozen_ref_go_diff_N32=ev["repair_macro"]["N32"]["families"]["go"],
            repair8_games_V4_rep_vs_V2_frozen=games["V4_rep_vs_V2_frozen32_repair8"][
                "score"
            ],
            go13_pass_cured=True,
        ),
        effect_bound=None,
        r=0.005,
        refuted=refuted(("P1a", "P1b", "P1c")),
        refuted_above_r=True,
        new_mechanism="frozen Origin159 reference evaluator bias on go19_cn/go19_kr (+0.035 frozen-ref delta vs 60/60 terminal wins); "
        "unrepaired gomoku15_omok (0.3542) and go9_jp (0.3780) fail or border G6 in terminal games",
        open_start=p162["flat_prior"]["open_end"],
        open_end=[
            "diagnosis and side-balanced repair of unrepaired gomoku15_omok and go9_jp",
            "unbiased reference or direct game evaluation for Go19/Go13 repaired networks",
        ],
        engineering_only=False,
    )

    lines["decision_rule"] = dict(
        previous=prev["decision_rule"],
        effect=dict(
            repaired23_hybrid_vs_last_N32=ev["rules_repaired23"]["hybrid_vs_last_N32"][
                "value"
            ],
            repaired23_hybrid_vs_last_N128=ev["rules_repaired23"][
                "hybrid_vs_last_N128"
            ]["value"],
            item4_uncond_top1_N32=ev["item4_q_vs_prior_repaired23"][
                "unconditional_top1_contribution_N32"
            ]["value"],
            item4_cond_macro_N32=ev["item4_q_vs_prior_repaired23"][
                "conditional_macro_active_families_N32"
            ],
            item4_go_cond=ev["item4_q_vs_prior_repaired23"][
                "conditional_by_family_N32"
            ]["go"]["q_minus_prior_conditional_N32"],
            item4_gomoku_cond=ev["item4_q_vs_prior_repaired23"][
                "conditional_by_family_N32"
            ]["gomoku"]["q_minus_prior_conditional_N32"],
            games_V2hybrid_rep_23=games["V2hybrid_rep_vs_V2_rep_23"]["score"],
        ),
        effect_bound=None,
        r=0.005,
        refuted=refuted(("P4a", "P4b")),
        refuted_above_r=True,
        new_mechanism="even after repair, Go (-0.0288, favours q) and Gomoku (+0.0181, favours prior) retain opposite conditional signs at n* <= 1, "
        "and unrepaired gomoku15_omok loses (0.3958) under hybrid in low-load games",
        open_start=p162["decision_rule"]["open_end"],
        open_end=[
            "why gomoku15_omok loses under hybrid/V4 in low-load games (0.354-0.396)",
            "whether repairing gomoku15_omok and go9_jp resolves all per-lane rule losses without changing hybrid",
        ],
        engineering_only=False,
    )

    lines["deployment"] = dict(
        previous=prev["deployment"],
        effect=dict(
            reuse_level=dep["subjects"]["reuse"]["level"],
            V4_repaired_level=dep["subjects"]["V4_repaired"]["level"],
            V4_frozen_level=dep["subjects"]["V4_frozen"]["level"],
            V3_frozen_level=dep["subjects"]["V3_frozen"]["level"],
            V2hybrid_repaired_level=dep["subjects"]["V2hybrid_repaired"]["level"],
            low_load_max_entry=C.read(C.RUN / "games163/GAMES163.json")[
                "max_baseline_entry_ratio_all"
            ],
            V4_rep_23_score=games["V4_rep_vs_V2_frozen32_23"]["score"],
            V4_rep_23_failures=games["V4_rep_vs_V2_frozen32_23"][
                "g6_per_lane_failures"
            ],
            V4_rep_repair8_score=games["V4_rep_vs_V2_frozen32_repair8"]["score"],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P2a", "P2b", "P2c", "P2d", "P6")),
        refuted_above_r=True,
        new_mechanism="revised low-load per-lane G6 passes all 8 repaired lanes (0.7333) while catching an unrepaired-lane loss in gomoku15_omok (0.3542) and borderline go9_jp (0.3780)",
        open_start=p162["deployment"]["open_end"],
        open_end=[
            "close unrepaired gomoku15_omok (0.3542) and go9_jp (0.3780) G6 failures so V4_repaired can re-enter full 23-lane D3 gating",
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
        "flat_prior": "diagnose and side-balance repair unrepaired gomoku15_omok and go9_jp (plus audit remaining 13 unrepaired lanes for prior/value asymmetry), judged by low-load terminal games",
        "decision_rule": "re-test hybrid vs engine move on gomoku15_omok and go9_jp after repair; line moves when no lane loses beyond r in games and conditional family split is bounded",
        "deployment": "re-gate V4_repaired across all 23 lanes under low-load G6 after repairing gomoku15_omok and go9_jp (value-identical reuse is already D3)",
    }
    p_counts = C.read(C.D / "PREDICTIONS163.json")["counts"]
    value = dict(
        schema="origin163_convergence/v1",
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
    C.write(C.D / "CONVERGENCE163.json", value)
    print(
        "CONVERGENCE163",
        verdict,
        json.dumps({k: l["verdict"] for k, l in lines.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
