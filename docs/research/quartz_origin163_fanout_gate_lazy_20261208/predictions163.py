#!/usr/bin/env python3
"""C10: audit all 15 frozen R10 predictions verbatim without threshold drift -> PREDICTIONS163.json."""

import json

import common163 as C


def main():
    frozen = C.read(C.D / "PREDICTIONS163_FROZEN.json")
    c05 = C.read(C.D / "C05_CHECK.json")
    c06 = C.read(C.D / "C06_CHECK.json")
    c07 = C.read(C.D / "C07_CHECK.json")
    c08 = C.read(C.D / "C08_CHECK.json")
    c09 = C.read(C.D / "C09_CHECK.json")
    ev = C.read(C.RUN / "learning163/EVAL163_SUMMARY.json")
    g = C.read(C.RUN / "games163/GAMES163.json")

    obs = {
        "P1a": (
            c06["predictions"]["P1a"],
            dict(
                max_repaired_fanout_N32=c06["p1a_max_fanout_N32"],
                threshold="< 0.25",
                per_lane={
                    l: d["repaired_fanout_N32"] for l, d in ev["repair8"].items()
                },
            ),
        ),
        "P1b": (
            c06["predictions"]["P1b"],
            dict(
                macro_repaired_minus_frozen_N32=c06["p1b_repair_macro_N32"]["value"],
                ci95=c06["p1b_repair_macro_N32"]["ci95"],
                families=c06["p1b_repair_macro_N32"]["families"],
                threshold="macro <= -0.005 and max_family <= +0.002",
                diagnostic_note="Refuted on Origin159 frozen reference (go +0.00725 from go19_cn/kr); "
                "segregated own-ref favours repaired in 6/8 lanes and C09 games win 0.7333 (60/60 Go19).",
            ),
        ),
        "P1c": (
            c09["predictions"]["P1c"],
            dict(
                go13_cn=c09["go13_pass_repaired"]["go13_cn"],
                go13_kr=c09["go13_pass_repaired"]["go13_kr"],
                threshold="abs(cand - base) <= 0.05 in both go13_cn and go13_kr",
            ),
        ),
        "P2a": (
            c09["predictions"]["P2a"],
            dict(
                max_baseline_entry_ratio=c09["max_baseline_entry_ratio"],
                low_load_valid_all=c09["low_load_valid_all"],
                threshold="< 0.50",
            ),
        ),
        "P2b": (
            c09["predictions"]["P2b"],
            dict(
                score=c09["panel_scores"]["V3_vs_V2_frozen32"]["score"],
                ci95=c09["panel_scores"]["V3_vs_V2_frozen32"]["ci95"],
                per_lane_failures=c09["panel_scores"]["V3_vs_V2_frozen32"][
                    "per_lane_failures"
                ],
                threshold="0.48 <= score <= 0.552 and fails go13_cn or go13_kr",
            ),
        ),
        "P2c": (
            c09["predictions"]["P2c"],
            dict(
                score=c09["panel_scores"]["V2hybrid_vs_V2_frozen32"]["score"],
                ci95=c09["panel_scores"]["V2hybrid_vs_V2_frozen32"]["ci95"],
                per_lane_failures=c09["panel_scores"]["V2hybrid_vs_V2_frozen32"][
                    "per_lane_failures"
                ],
                threshold="score >= 0.50 and lb95 >= 0.45 and fails go13_cn or go13_kr",
            ),
        ),
        "P2d": (
            c09["predictions"]["P2d"],
            dict(
                score=c09["panel_scores"]["V4_rep_vs_V2_frozen32_23"]["score"],
                ci95=c09["panel_scores"]["V4_rep_vs_V2_frozen32_23"]["ci95"],
                per_lane_failures=c09["panel_scores"]["V4_rep_vs_V2_frozen32_23"][
                    "per_lane_failures"
                ],
                repair8_score=c09["panel_scores"]["V4_rep_vs_V2_frozen32_repair8"][
                    "score"
                ],
                repair8_failures=c09["panel_scores"]["V4_rep_vs_V2_frozen32_repair8"][
                    "per_lane_failures"
                ],
                threshold="score >= 0.50 and lb95 >= 0.45 and 0 per-lane failures",
            ),
        ),
        "P3a": (
            c05["predictions"]["P3a"],
            dict(
                lazypref_large12_N128=c05["subsets"]["lazypref_large12_N128"],
                lazy162_large12_N128=c05["subsets"]["lazy162_large12_N128"],
            ),
        ),
        "P3b": (
            c05["predictions"]["P3b"],
            dict(
                reuse_large12_N128=c05["subsets"]["reuse_large12_N128"],
                reuse_min_lane_N32=c05["subsets"]["reuse_min_lane_N32"],
                reuse_min_lane_N128=c05["subsets"]["reuse_min_lane_N128"],
            ),
        ),
        "P3c": (
            c05["predictions"]["P3c"],
            dict(
                reuse_small11_N32=c05["subsets"]["reuse_small11_N32"],
                reuse_small11_N128=c05["subsets"]["reuse_small11_N128"],
                reuse_macro_N32=c05["ratios"]["reuse_N32"]["ratio"],
                reuse_macro_N128=c05["ratios"]["reuse_N128"]["ratio"],
                v4_macro_N32=c05["ratios"]["v4_N32"]["ratio"],
                v4_macro_N128=c05["ratios"]["v4_N128"]["ratio"],
                g4_pass=c05["regime"]["g4_pass"],
                V4_over_1_5=c05["regime"]["over_1_5"]["V4"],
            ),
        ),
        "P4a": (
            c06["predictions"]["P4a"],
            dict(
                N32=c06["p4a_repaired23_hybrid_N32"],
                N128=c06["p4a_repaired23_hybrid_N128"],
            ),
        ),
        "P4b": (
            c06["predictions"]["P4b"],
            dict(
                unconditional_macro_N32=c06["p4b_item4_n_le_1"][
                    "unconditional_macro_N32"
                ]["value"],
                conditional_macro_active_families_N32=c06["p4b_item4_n_le_1"][
                    "conditional_macro_active_families_N32"
                ],
                by_family_N32=c06["p4b_item4_n_le_1"]["by_family_N32"],
                threshold=">= -0.002",
            ),
        ),
        "P5a": (
            c07["predictions"]["P5a"],
            dict(
                last_2k=c07["summary"]["last"]["2000"]["mean_width_flip_rate"],
                last_20k=c07["summary"]["last"]["20000"]["mean_width_flip_rate"],
                hybrid_2k=c07["summary"]["hybrid"]["2000"]["mean_width_flip_rate"],
                hybrid_20k=c07["summary"]["hybrid"]["20000"]["mean_width_flip_rate"],
            ),
        ),
        "P5b": (
            c07["predictions"]["P5b"],
            dict(
                hybrid_20k_ge90=c07["summary"]["hybrid"]["20000"][
                    "lanes_ge90pct_width_stable"
                ],
                hybrid_20k_100=c07["summary"]["hybrid"]["20000"][
                    "lanes_100pct_width_stable"
                ],
                e4_mismatches=c07["identity_E4"]["mismatches"],
                e4_decisions=c07["identity_E4"]["decisions"],
            ),
        ),
        "P6": (
            c08["p6_passed"],
            dict(
                bit_identical_to_c02=c08["build"]["bit_identical_to_c02"],
                tests=c08["build"]["tests"],
                sha256=c08["build"]["sha256"],
            ),
        ),
    }

    preds = {}
    for item in frozen["predictions"]:
        pid = item["id"]
        ok, measured = obs[pid]
        preds[pid] = dict(
            id=pid,
            line=item["line"],
            stage=item["stage"],
            statement=item["statement"],
            criterion=item["criterion"],
            verdict="held" if ok else "refuted",
            measured=measured,
        )
    held = sum(v["verdict"] == "held" for v in preds.values())
    refuted = sum(v["verdict"] == "refuted" for v in preds.values())
    out = dict(
        schema="origin163_predictions_audit/v1",
        frozen_sha256=C.sha(C.D / "PREDICTIONS163_FROZEN.json"),
        counts=dict(
            total=len(preds),
            held=held,
            refuted=refuted,
            untested=0,
            surprise_rate=refuted / len(preds),
        ),
        predictions=preds,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "PREDICTIONS163.json", out)
    print(
        "PREDICTIONS163",
        json.dumps(out["counts"]),
        "refuted=",
        [k for k, v in preds.items() if v["verdict"] == "refuted"],
        flush=True,
    )


if __name__ == "__main__":
    main()
