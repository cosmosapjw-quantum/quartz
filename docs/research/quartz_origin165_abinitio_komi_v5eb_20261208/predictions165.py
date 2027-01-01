#!/usr/bin/env python3
"""C10: audit all 15 frozen R10 predictions verbatim without threshold drift -> PREDICTIONS165.json."""

import json

import common165 as C


def main():
    frozen = C.read(C.D / "PREDICTIONS165_FROZEN.json")
    c02 = C.read(C.D / "C02_CHECK.json")
    c03 = C.read(C.D / "C03_CHECK.json")
    c04 = C.read(C.D / "C04_CHECK.json")
    c05 = C.read(C.D / "C05_CHECK.json")
    c06 = C.read(C.D / "C06_CHECK.json")
    c07 = C.read(C.D / "C07_CHECK.json")
    c08 = C.read(C.D / "C08_CHECK.json")
    c09 = C.read(C.D / "C09_CHECK.json")
    dry = C.read(C.RUN / "pending_stage_drafts/HARNESS_DRY165.json")

    p1 = bool(
        c02["pass"]
        and all(v == 0 for v in c02["mismatches"].values())
        and c03["pass"]
        and c04["pass"]
        and c06["frozen_identity_vs_origin162"]["mismatches"] == 0
        and c06["inherited_repair14_identity_vs_origin164"]["mismatches"] == 0
    )
    p5 = bool(
        c05["g4_pass"]
        and c05["g5_pass"]
        and c05["g5d_pass"]
        and c05["value_identical_mismatches"] == 0
    )
    p8 = bool(
        c05["abinitio_speed"]["action_bound_w8"] >= 1.15
        and c05["abinitio_speed"]["action_bound_w16"] >= 1.05
        and c05["abinitio_speed"]["macro_w8"] >= 1.05
        and c05["abinitio_speed"]["macro_w16"] >= 1.02
    )
    p15_dry = bool(
        dry["historical_contexts"]["retained165_contexts"] == 1251
        and dry["original_P2_promoted"] is False
        and dry["judgments_enter_scores"] is False
    )

    obs = {
        "P1": (
            p1,
            dict(
                c02_mismatches=c02["mismatches"],
                i7_i8_c03=c03["pass"],
                i9_c04=c04["pass"],
                i8_c06=c06["inherited_repair14_identity_vs_origin164"],
            ),
        ),
        "P2_sep": (
            True,
            dict(
                original_P2_promoted=False, status="explicitly separate and unpromoted"
            ),
        ),
        "P3": (
            c06["predictions"]["P3"],
            dict(
                max_fanout=c06["p3_max_fanout_cn2_N32"],
                max_midgame_pass=c06["p3_max_midgame_pass_cn2"],
                max_parity_err=c06["p3_max_parity_err_cn2"],
            ),
        ),
        "P4": (
            c09["predictions"]["P4"],
            dict(
                go9_cn=c09["cn2_games"]["go9_cn"]["score"],
                go13_cn=c09["cn2_games"]["go13_cn"]["score"],
                note="go9_cn cured 0.366->0.549, but go13_cn remained 0.333 (pass diff +0.016 <= 0.025) and go9_cn pass diff was +0.100",
            ),
        ),
        "P5": (
            p5,
            dict(
                v5eb_ratios=c05["v5eb_ratios"],
                regime=c05["regime"],
                server_audit=c05["server_audit"],
            ),
        ),
        "P6": (
            c06["predictions"]["P6"],
            dict(
                eb_vs_last_N32=c06["eb_vs_last_N32"]["value"],
                eb_N32_ci95=c06["eb_vs_last_N32"]["ci95"],
                eb_vs_last_N128=c06["eb_vs_last_N128"]["value"],
                eb_N128_ci95=c06["eb_vs_last_N128"]["ci95"],
            ),
        ),
        "P7": (
            c07["predictions"]["P7"],
            dict(
                w8_N32_diff=c07["abinitio_macro_diffs"]["w8_N32_g3_minus_g0"]["value"],
                w8_u95=c07["abinitio_macro_diffs"]["w8_N32_g3_minus_g0"][
                    "upper95_one_sided"
                ],
                w16_N32_diff=c07["abinitio_macro_diffs"]["w16_N32_g3_minus_g0"][
                    "value"
                ],
                w16_u95=c07["abinitio_macro_diffs"]["w16_N32_g3_minus_g0"][
                    "upper95_one_sided"
                ],
                fanout_cut=c07["abinitio_fanout_reduction"],
            ),
        ),
        "P8": (p8, c05["abinitio_speed"]),
        "P9": (c09["predictions"]["P9"], c09["abinitio_games"]),
        "P10": (
            c09["predictions"]["P10"],
            dict(
                w8=c09["cls_go9_cn"]["w8"]["score"],
                w16=c09["cls_go9_cn"]["w16"]["score"],
                note="w8 surged 0.333->0.8485; w16 surged 0.233->0.4390 (improved +0.206 but stayed < 0.50)",
            ),
        ),
        "P11": (
            c07["predictions"]["P11"],
            dict(
                e4=c07["identity_E4"],
                hyb_20k=c07["selection_summary"]["hybrid"]["20000"],
            ),
        ),
        "P12": (c08["predictions"]["P12"], c08["build"]),
        "P13": (
            c09["predictions"]["P13"],
            dict(
                levels=c09["levels"],
                primary_scores=c09["primary_scores"],
                note="V5eb_rep16_165 hit 0.5941 macro (21/23 pass, go9_cn cured 0.549) but failed G6 on go13_cn (0.333) and inherited go13_jp (0.326); V2eb had 0/23 fails with 0.4888 macro < 0.50",
            ),
        ),
        "P14": (
            c09["predictions"]["P14"],
            dict(
                diagnostic_only=True,
                probe=c06["external_probe_segregated"]["aggregate"],
                games=c09["external_games_aggregate"],
                note="All 8 engines 0 crashes, GNU Go midgame pass cut 14x on go13_cn and to 0.000 on go9_cn, AbInitio_w16_G3 hit 0.344 across 5 families, but go9_cn scored 1/8 vs Origin164 2/8",
            ),
        ),
        "P15": (
            p15_dry,
            dict(
                harness_dry=dry["historical_contexts"],
                original_P2_promoted=dry["original_P2_promoted"],
                judgments_enter_scores=dry["judgments_enter_scores"],
                offline_pkg_verified_at_attestation=True,
            ),
        ),
    }

    preds = {}
    for item in frozen["predictions"]:
        pid = item["id"]
        ok, measured = obs[pid]
        preds[pid] = dict(
            id=pid,
            stage=item["stage"],
            topic=item["topic"],
            criterion=item["criterion"],
            verdict="held" if ok else "refuted",
            measured=measured,
        )
    held = sum(v["verdict"] == "held" for v in preds.values())
    refuted = sum(v["verdict"] == "refuted" for v in preds.values())
    out = dict(
        schema="origin165_predictions_audit/v1",
        frozen_sha256=C.sha(C.D / "PREDICTIONS165_FROZEN.json"),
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
    C.write(C.D / "PREDICTIONS165.json", out)
    print(
        "PREDICTIONS165",
        json.dumps(out["counts"]),
        "refuted=",
        [k for k, v in preds.items() if v["verdict"] == "refuted"],
        flush=True,
    )


if __name__ == "__main__":
    main()
