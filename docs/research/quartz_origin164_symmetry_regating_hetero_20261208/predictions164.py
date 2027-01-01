#!/usr/bin/env python3
"""C10: audit all 14 frozen R10 predictions verbatim without threshold drift -> PREDICTIONS164.json."""

import json

import common164 as C


def main():
    frozen = C.read(C.D / "PREDICTIONS164_FROZEN.json")
    c05 = C.read(C.D / "C05_CHECK.json")
    c06 = C.read(C.D / "C06_CHECK.json")
    c07 = C.read(C.D / "C07_CHECK.json")
    c08 = C.read(C.D / "C08_CHECK.json")
    c09 = C.read(C.D / "C09_CHECK.json")
    ev = C.read(C.RUN / "learning164/EVAL164_SUMMARY.json")

    obs = {
        "P1a": (
            c06["predictions"]["P1a"],
            dict(
                max_fanout_repair8_164_N32=c06["p1a_max_fanout_repair8_164_N32"],
                max_fanout_repair16_N32=c06["p1a_max_fanout_repair16_N32"],
                per_lane={
                    l: d["repaired_fanout_N32"] for l, d in ev["repair8_164"].items()
                },
            ),
        ),
        "P1b": (
            c06["predictions"]["P1b"],
            dict(
                max_abs_parity_v_repair8_164=c06["p1b_max_abs_parity_v_repair8_164"],
                per_lane={
                    l: dict(p0=d["repaired_raw_v_p0"], p1=d["repaired_raw_v_p1"])
                    for l, d in ev["repair8_164"].items()
                },
            ),
        ),
        "P1c": (
            c09["predictions"]["P1c"],
            dict(
                **c09["p1c_detail"],
                diagnostic_note="gomoku15_omok surged 0.354->0.656 and repair8_164 mean reached 0.609 (>0.55), "
                "but go9_jp landed on 0.5000 (not >0.50) and Chinese-rules go9_cn failed G6 (0.366) with doubled pass share.",
            ),
        ),
        "P2a": (
            c09["predictions"]["P2a"],
            dict(
                max_baseline_entry_ratio=c09["max_baseline_entry_ratio"],
                low_load_valid_all=c09["low_load_valid_all"],
            ),
        ),
        "P2b": (
            c09["predictions"]["P2b"],
            dict(
                **c09["panel_scores"]["V4_rep16_vs_V2_frozen32_23"],
                diagnostic_note="6-family macro reached 0.5983 (ci95 [0.573, 0.623], 21/23 lanes passed), "
                "refuted strictly by 2 Chinese-rules Go per-lane G6 failures (go9_cn=0.366, go13_cn=0.375).",
            ),
        ),
        "P2c": (
            c09["predictions"]["P2c"],
            dict(
                **c09["panel_scores"]["V2hybrid_rep16_vs_V2_rep16_23"],
                diagnostic_note="Macro reached 0.5094 (22/23 lanes passed), refuted strictly by 1 per-lane G6 failure on hex5 (0.396).",
            ),
        ),
        "P3a": (
            c05["predictions"]["P3a"],
            dict(
                reuse_N32=c05["ratios"]["reuse_N32"]["ratio"],
                reuse_N128=c05["ratios"]["reuse_N128"]["ratio"],
                v5_N32=c05["ratios"]["v5_N32"]["ratio"],
                v5_N128=c05["ratios"]["v5_N128"]["ratio"],
                reuse_large12_N128=c05["subsets"]["reuse_large12_N128"],
                v5_large12_N128=c05["subsets"]["v5_large12_N128"],
                reuse_min_N128=c05["subsets"]["reuse_min_lane_N128"],
                v5_min_N128=c05["subsets"]["v5_min_lane_N128"],
                g4=c05["regime"],
            ),
        ),
        "P3b": (
            c05["predictions"]["P3b"],
            c05["server_audit"],
        ),
        "P4a": (
            c06["predictions"]["P4a"],
            dict(
                hybrid_N32=c06["hybrid_vs_last_N32"],
                hybrid_N128=c06["hybrid_vs_last_N128"],
                eb_N32=c06["eb_vs_last_N32"],
                eb_N128=c06["eb_vs_last_N128"],
                eb_vs_hybrid_N32=c06["eb_vs_hybrid_N32"],
            ),
        ),
        "P4b": (
            c09["predictions"]["P4b"],
            dict(
                **c09["panel_scores"]["V2eb_rep16_vs_V2_rep16_23"],
                deploy_level=c09["levels_c09"]["V2eb_rep16"][0],
            ),
        ),
        "P5a": (
            c09["predictions"]["P5a"],
            dict(
                impact_static=c07["impact_checks"],
                impact_aggregate=c07["impact_aggregate"],
                games=c09["p5a_games"],
            ),
        ),
        "P5b": (
            c07["predictions"]["P5b"],
            dict(
                hybrid_20k=c07["selection_summary"]["hybrid"]["20000"],
                last_20k=c07["selection_summary"]["last"]["20000"],
                e4=c07["identity_E4"],
            ),
        ),
        "P6a": (
            c09["predictions"]["P6a"],
            dict(
                diagnostic_only=True,
                probe=c06["external_probe_segregated"],
                games=c09["external_games_segregated"],
            ),
        ),
        "P6b": (
            c08["predictions"]["P6b"],
            dict(
                bit_identical_to_c02=c08["build"]["bit_identical_to_c02"],
                tests=c08["build"]["tests"],
                sha256=c08["build"]["sha256"],
            ),
        ),
    }

    stage_map = dict(
        P1a="C06",
        P1b="C06",
        P1c="C09",
        P2a="C09",
        P2b="C09",
        P2c="C09",
        P3a="C05",
        P3b="C05",
        P4a="C06",
        P4b="C09",
        P5a="C07/C09",
        P5b="C07",
        P6a="C06/C09",
        P6b="C02/C08",
    )
    preds = {}
    for item in frozen["predictions"]:
        pid = item["id"]
        ok, measured = obs[pid]
        preds[pid] = dict(
            id=pid,
            line=item["line"],
            stage=stage_map[pid],
            statement=item["statement"],
            threshold=item["threshold"],
            verdict="held" if ok else "refuted",
            measured=measured,
        )
    held = sum(v["verdict"] == "held" for v in preds.values())
    refuted = sum(v["verdict"] == "refuted" for v in preds.values())
    out = dict(
        schema="origin164_predictions_audit/v1",
        frozen_sha256=C.sha(C.D / "PREDICTIONS164_FROZEN.json"),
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
    C.write(C.D / "PREDICTIONS164.json", out)
    print(
        "PREDICTIONS164",
        json.dumps(out["counts"]),
        "refuted=",
        [k for k, v in preds.items() if v["verdict"] == "refuted"],
        flush=True,
    )


if __name__ == "__main__":
    main()
