#!/usr/bin/env python3
"""C10: compile per-lane Origin164 master table across all 23 lanes -> LANES164.json."""

import json

import common164 as C
import engine164 as E


def main():
    tm = C.read(C.RUN / "timing164/TIMING164.json")["per_lane"]
    ev = C.read(C.RUN / "learning164/EVAL164_SUMMARY.json")
    sel = C.read(C.RUN / "learning164/SELECTION164.json")
    imp = C.read(C.RUN / "learning164/IMPACT_EVAL164.json")["lanes"]
    g = C.read(C.RUN / "games164/GAMES164.json")["panels"]
    c03 = C.read(C.D / "C03_CHECK.json")
    c04_sel = C.read(C.RUN / "models164/repaired/REPAIR164_SELECT.json")["lanes"]

    lanes = {}
    for lane in E.lanes():
        is_rep16 = lane in E.REPAIR16
        is_rep8_164 = lane in E.REPAIR8_164
        is_large = lane in E.LARGE12
        t = tm[lane]
        e = ev["per_lane"][lane]
        can = sel["canonical"]["hybrid"][lane]["deploy"]
        stb = sel["stability"]["hybrid"]["20000"][lane]
        rec = dict(
            lane=lane,
            family=E.family(lane),
            repaired16_lane=is_rep16,
            repaired8_164_lane=is_rep8_164,
            large12=is_large,
            timing=dict(
                reuse_N32=t["ratio_reuse_process_N32"],
                reuse_N128=t["ratio_reuse_process_N128"],
                v4_N32=t["ratio_v4_process_N32"],
                v4_N128=t["ratio_v4_process_N128"],
                v5_N32=t["ratio_v5_process_N32"],
                v5_N128=t["ratio_v5_process_N128"],
                v4_rb0_N32=t["ratio_v4_rb0_process_N32"],
                v4_rb0_N128=t["ratio_v4_rb0_process_N128"],
                reused_buckets_N32=t["reused_median"]["b164_reuse_N32"],
                reused_buckets_N128=t["reused_median"]["b164_reuse_N128"],
            ),
            evaluation=e,
            selection_20k_hybrid=dict(
                canonical_arm=can["arm"],
                canonical_width=can["width"],
                exact_canonical_match_rate=stb["exact_canonical_match_rate"],
                modal_width_agreement=stb["modal_width_agreement"],
            ),
            games=dict(
                V4_rep16_vs_V2_frozen32_23=g["V4_rep16_vs_V2_frozen32_23"]["per_lane"][
                    lane
                ],
                V2hybrid_rep16_vs_V2_rep16_23=g["V2hybrid_rep16_vs_V2_rep16_23"][
                    "per_lane"
                ][lane],
                V2eb_rep16_vs_V2_rep16_23=g["V2eb_rep16_vs_V2_rep16_23"]["per_lane"][
                    lane
                ],
            ),
        )
        if is_rep16:
            rec["repair16_test"] = ev["repair16"][lane]
        if is_rep8_164:
            rec["repair8_164"] = dict(
                cal_select=c04_sel[lane],
                c06_test=ev["repair8_164"][lane],
                own_ref_diag_only=(ev.get("segregated_own_evaluator_diagnostic") or {})
                .get("lanes", {})
                .get(lane),
                cls_impact_eval=imp[lane],
                cls_games_w8=g["SmallNN_evb_vs_frozen_w8"]["per_lane"][lane],
                cls_games_w16=g["SmallNN_evb_vs_frozen_w16"]["per_lane"][lane],
            )
        lanes[lane] = rec

    out = dict(
        schema="origin164_lanes/v1",
        count=len(lanes),
        repair16=list(E.REPAIR16),
        repair8_164=list(E.REPAIR8_164),
        repair8_163=list(E.REPAIR8_163),
        large12=list(E.LARGE12),
        lanes=lanes,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "LANES164.json", out)
    print("LANES164", len(lanes), "lanes written", flush=True)


if __name__ == "__main__":
    main()
