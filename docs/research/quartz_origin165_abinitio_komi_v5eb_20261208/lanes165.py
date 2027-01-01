#!/usr/bin/env python3
"""C10: compile per-lane Origin165 master table across all 23 lanes -> LANES165.json."""

import json

import common165 as C
import engine165 as E


def main():
    tm = C.read(C.RUN / "timing165/TIMING165.json")["per_lane"]
    ev = C.read(C.RUN / "learning165/EVAL165_SUMMARY.json")
    sel = C.read(C.RUN / "learning165/SELECTION165.json")
    ab = C.read(C.RUN / "learning165/ABINITIO_EVAL165.json")
    ab_sp = C.read(C.RUN / "timing165/ABINITIO_SPEED165.json")["lanes"]
    g = C.read(C.RUN / "games165/GAMES165.json")["panels"]
    c03_sel = C.read(C.RUN / "models165/repaired/REPAIR165_SELECT.json")["lanes"]

    lanes = {}
    for lane in E.lanes():
        is_rep16 = lane in E.REPAIR16
        is_cn2 = lane in E.REPAIR_CN2_165
        is_ab8 = lane in E.ABINITIO8_165
        is_large = lane in E.LARGE12
        t = tm[lane]
        e = ev["per_lane"][lane]
        can = sel["canonical"]["hybrid"][lane]["deploy"]
        stb = sel["stability"]["hybrid"]["20000"][lane]
        rec = dict(
            lane=lane,
            family=E.family(lane),
            repaired16_lane=is_rep16,
            repaired_cn2_165_lane=is_cn2,
            abinitio8_lane=is_ab8,
            large12=is_large,
            timing=dict(
                reuse_N32=t["ratio_reuse_process_N32"],
                reuse_N128=t["ratio_reuse_process_N128"],
                v5_N32=t["ratio_v5_process_N32"],
                v5_N128=t["ratio_v5_process_N128"],
                v5eb_N32=t["ratio_v5eb_process_N32"],
                v5eb_N128=t["ratio_v5eb_process_N128"],
                v5eb_rb0_N32=t["ratio_v5eb_rb0_process_N32"],
                v5eb_rb0_N128=t["ratio_v5eb_rb0_process_N128"],
            ),
            evaluation=e,
            selection_20k_hybrid=dict(
                canonical_arm=can["arm"],
                canonical_width=can["width"],
                exact_canonical_match_rate=stb["exact_canonical_match_rate"],
                modal_width_agreement=stb["modal_width_agreement"],
            ),
            games=dict(
                V5eb_rep16_165_vs_V2_frozen32_23=g["V5eb_rep16_165_vs_V2_frozen32_23"][
                    "per_lane"
                ][lane],
                V2eb_rep16_165_vs_V2_rep16_165_23=g[
                    "V2eb_rep16_165_vs_V2_rep16_165_23"
                ]["per_lane"][lane],
            ),
        )
        if is_rep16:
            rec["repair16_test"] = ev["repair16"][lane]
        if is_cn2:
            rec["repair_cn2_165"] = dict(
                cal_select=c03_sel[lane],
                c06_test=ev["repair_cn2_165"][lane],
                own_ref_diag_only=(ev.get("segregated_own_evaluator_diagnostic") or {})
                .get("lanes", {})
                .get(lane),
            )
        if is_ab8:
            rec["abinitio_165"] = dict(
                speed=ab_sp[lane],
                heldout_eval=ab["per_lane"][lane],
                games=dict(
                    w8_vs_Gen0=g["AbInitio_w8_G3_vs_Gen0_w8"]["per_lane"][lane],
                    w16_vs_Gen0=g["AbInitio_w16_G3_vs_Gen0_w16"]["per_lane"][lane],
                    w8_vs_frozen32=g["AbInitio_w8_G3_V5eb_vs_V2_frozen32"]["per_lane"][
                        lane
                    ],
                    w16_vs_frozen32=g["AbInitio_w16_G3_V5eb_vs_V2_frozen32"][
                        "per_lane"
                    ][lane],
                ),
            )
        if lane == "go9_cn":
            rec["cls_followup_go9_cn"] = dict(
                static=ab["go9_cn_cls_followup"]["arms"],
                games_w8=g["SmallNN_evb_vs_frozen_w8"]["per_lane"]["go9_cn"],
                games_w16=g["SmallNN_evb_vs_frozen_w16"]["per_lane"]["go9_cn"],
            )
        lanes[lane] = rec

    out = dict(
        schema="origin165_lanes/v1",
        count=len(lanes),
        repair16=list(E.REPAIR16),
        repair_cn2_165=list(E.REPAIR_CN2_165),
        repair14_inherited164=list(E.REPAIR14_INHERITED164),
        abinitio8_165=list(E.ABINITIO8_165),
        large12=list(E.LARGE12),
        lanes=lanes,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "LANES165.json", out)
    print("LANES165", len(lanes), "lanes written", flush=True)


if __name__ == "__main__":
    main()
