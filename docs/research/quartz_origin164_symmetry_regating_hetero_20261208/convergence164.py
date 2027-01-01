#!/usr/bin/env python3
"""C10: apply the R09 convergence rule mechanically per research line -> CONVERGENCE164.json.

Resolution r: typed regret 0.005, CPU 5%, game score 0.025.
At most one step toward converged per line per round; can fall back any number.
"""

import json

import common164 as C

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
    pred = C.read(C.D / "PREDICTIONS164.json")["predictions"]
    tm = C.read(C.RUN / "timing164/TIMING164.json")
    rg = C.read(C.RUN / "regime164/REGIME164.json")["arms"]
    sa = C.read(C.RUN / "timing164/TT_SERVER_AUDIT164.json")
    ev = C.read(C.RUN / "learning164/EVAL164_SUMMARY.json")
    sel = C.read(C.RUN / "learning164/SELECTION164.json")
    imp = C.read(C.RUN / "learning164/IMPACT_EVAL164.json")
    dep = C.read(C.RUN / "deploy164/DEPLOY164.json")
    games = C.read(C.RUN / "games164/GAMES164.json")["panels"]
    p163 = C.read(C.P163 / "CONVERGENCE163.json")["lines"]
    prev = {k: v["verdict"] for k, v in p163.items()}
    refuted = lambda keys: [k for k in keys if pred[k]["verdict"] == "refuted"]

    lines = {}

    lines["cost"] = dict(
        previous=prev["cost"],
        effect="not worked on (value-identical micro-optimization remained stopped outside G5d pool lifecycle)",
        effect_bound=0.0,
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=p163["cost"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["budget"] = dict(
        previous=prev["budget"],
        effect=dict(
            V2_over_1_5=rg["V2"]["over_1_5"],
            V5_over_1_5=rg["V5"]["over_1_5"],
            V5_over_3=rg["V5"]["over_3"],
            queries=rg["V5"]["queries"],
        ),
        effect_bound=rg["V5"]["over_1_5"] / rg["V5"]["queries"],
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=p163["budget"]["open_end"],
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
        open_start=p163["students"]["open_end"],
        open_end=[],
        engineering_only=True,
    )

    lines["entry"] = dict(
        previous=prev["entry"],
        effect=dict(
            reuse_macro_N32=tm["ratios"]["reuse_process_N32"]["ratio"],
            reuse_macro_N128=tm["ratios"]["reuse_process_N128"]["ratio"],
            v5_macro_N32=tm["ratios"]["v5_process_N32"]["ratio"],
            v5_macro_N128=tm["ratios"]["v5_process_N128"]["ratio"],
            reuse_large12_N128=tm["subsets"]["reuse_process"]["N128"][
                "large12_geomean"
            ],
            g5d_max_pool_mib=sa["v5_stress"]["max_pool_mib"],
            g5d_rss_drift_mib=sa["v5_stress"]["rss_drift_r20_to_end_mib"],
            g5d_rb0_pool_bytes=sa["rollback0_control"]["max_pool_bytes"],
            reuse164_deploy_level=dep["subjects"]["reuse164"]["level"],
        ),
        effect_bound=0.0,
        r=0.05,
        refuted=refuted(("P3a", "P3b")),
        new_mechanism=None,
        open_start=p163["entry"]["open_end"],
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
        refuted=refuted(("P5b",)),
        new_mechanism=None,
        open_start=p163["selection"]["open_end"],
        open_end=["delta = 0.010 remains wide relative to small narrow-student gaps"],
        engineering_only=False,
    )

    lines["flat_prior"] = dict(
        previous=prev["flat_prior"],
        effect=dict(
            max_test_fanout_164_N32=ev["p1a_max_fanout_repair8_164_N32"],
            max_abs_parity_v_164=ev["p1b_max_abs_parity_v_repair8_164"],
            gomoku15_omok_game_score=games["V4_rep16_vs_V2_frozen32_23"]["per_lane"][
                "gomoku15_omok"
            ]["score"],
            go9_jp_game_score=games["V4_rep16_vs_V2_frozen32_23"]["per_lane"]["go9_jp"][
                "score"
            ],
            go9_cn_game_score=games["V4_rep16_vs_V2_frozen32_23"]["per_lane"]["go9_cn"][
                "score"
            ],
            go13_cn_game_score=games["V4_rep16_vs_V2_frozen32_23"]["per_lane"][
                "go13_cn"
            ]["score"],
            smallnn_w8_score=games["SmallNN_evb_vs_frozen_w8"]["score"],
            smallnn_w16_score=games["SmallNN_evb_vs_frozen_w16"]["score"],
            smallnn_w8_bias_l1=imp["aggregate"]["repaired_evb_w8"][
                "mean_parity_bias_l1"
            ],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P1a", "P1b", "P1c", "P5a", "P6a")),
        refuted_above_r=True,
        new_mechanism="naive zero-mean parity balancing on Chinese-rules Go (komi=7.5) doubled pass share on go9_cn (0.08 vs 0.04) and go13_cn (0.08 vs 0.05), causing both Chinese-rules lanes to lose in equal-CPU games (0.366, 0.375) even while Omok surged 0.354->0.656 and gomoku7 reached 0.917",
        open_start=p163["flat_prior"]["open_end"],
        open_end=[
            "komi-aware / pass-regularized repair specifically for Chinese-rules Go (go9_cn and go13_cn)",
        ],
        engineering_only=False,
    )

    lines["decision_rule"] = dict(
        previous=prev["decision_rule"],
        effect=dict(
            repaired16_hybrid_vs_last_N32=ev["rules_repaired16_23"][
                "hybrid_vs_last_N32"
            ]["value"],
            repaired16_eb_vs_last_N32=ev["rules_repaired16_23"]["eb_vs_last_N32"][
                "value"
            ],
            repaired16_eb_vs_hybrid_N32=ev["rules_repaired16_23"]["eb_vs_hybrid_N32"][
                "value"
            ],
            games_V2eb_rep16_23=games["V2eb_rep16_vs_V2_rep16_23"]["score"],
            games_V2eb_failures=games["V2eb_rep16_vs_V2_rep16_23"][
                "g6_per_lane_failures"
            ],
            V2eb_deploy_level=dep["subjects"]["V2eb_rep16"]["level"],
        ),
        effect_bound=abs(ev["rules_repaired16_23"]["eb_vs_hybrid_N32"]["value"]),
        r=0.005,
        refuted=refuted(("P4a", "P4b")),
        refuted_above_r=False,
        new_mechanism=None,
        open_start=p163["decision_rule"]["open_end"],
        open_end=[
            "verify combined V5_eb bundle (reuse164 + eb + repaired16 with Chinese-Go fix) in full 23-lane games",
        ],
        engineering_only=False,
    )

    lines["deployment"] = dict(
        previous=prev["deployment"],
        effect=dict(
            reuse164_level=dep["subjects"]["reuse164"]["level"],
            V2eb_rep16_level=dep["subjects"]["V2eb_rep16"]["level"],
            V2hybrid_rep16_level=dep["subjects"]["V2hybrid_rep16"]["level"],
            V4_rep16_level=dep["subjects"]["V4_rep16"]["level"],
            V5_rep16_level=dep["subjects"]["V5_rep16"]["level"],
            low_load_max_entry=C.read(C.RUN / "games164/GAMES164.json")[
                "max_baseline_entry_ratio_primary"
            ],
            V4_rep16_23_score=games["V4_rep16_vs_V2_frozen32_23"]["score"],
            V4_rep16_23_failures=games["V4_rep16_vs_V2_frozen32_23"][
                "g6_per_lane_failures"
            ],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P2a", "P2b", "P2c", "P6b")),
        refuted_above_r=True,
        new_mechanism="reuse164 (G5d) and V2eb_rep16 (0/23 G6 failures) both reached D3, while V5_rep16 (0.5983 macro, 21/23 pass) failed G6 solely on go9_cn (0.366) and go13_cn (0.375) and V2hybrid_rep16 failed solely on hex5 (0.396)",
        open_start=p163["deployment"]["open_end"],
        open_end=[
            "close Chinese-rules Go pass/komi failures (go9_cn, go13_cn) and ship V5_eb (capped reuse164 + eb) to full 23-lane D3",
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
        "flat_prior": "implement komi-aware and pass-regularized GPU repair for Chinese-rules Go (go9_cn, go13_cn), eliminating pass-share doubling while preserving parity balance",
        "deployment": "combine the two Origin164 D3 components (reuse164 + V2eb_rep16 -> V5_eb) with repaired Chinese-rules Go checkpoints and re-gate all 23 lanes under unchanged low-load G6",
    }
    p_counts = C.read(C.D / "PREDICTIONS164.json")["counts"]
    value = dict(
        schema="origin164_convergence/v1",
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
    C.write(C.D / "CONVERGENCE164.json", value)
    print(
        "CONVERGENCE164",
        verdict,
        json.dumps({k: l["verdict"] for k, l in lines.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
