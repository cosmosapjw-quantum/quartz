#!/usr/bin/env python3
"""C10: compile per-lane Origin163 master table across all 23 lanes -> LANES163.json."""

import json

import common163 as C
import engine163 as E


def main():
    tm = C.read(C.RUN / "timing163/TIMING163.json")["per_lane"]
    ev = C.read(C.RUN / "learning163/EVAL163_SUMMARY.json")
    sel = C.read(C.RUN / "learning163/SELECTION163.json")
    g = C.read(C.RUN / "games163/GAMES163.json")["panels"]
    c03 = C.read(C.D / "C03_CHECK.json")["per_lane"]
    c04 = C.read(C.D / "C04_CHECK.json")["per_lane"]

    lanes = {}
    for lane in E.lanes():
        is_rep = lane in E.REPAIR8
        is_large = lane in E.LARGE12
        t = tm[lane]
        e = ev["per_lane"][lane]
        can = sel["canonical"]["hybrid"][lane]["deploy"]
        stb = sel["stability"]["hybrid"]["20000"][lane]
        rec = dict(
            lane=lane,
            family=E.family(lane),
            repaired_lane=is_rep,
            large12=is_large,
            timing=dict(
                lazy162_N32=t["ratio_lazy162_process_N32"],
                lazy162_N128=t["ratio_lazy162_process_N128"],
                lazypref_N32=t["ratio_lazypref_process_N32"],
                lazypref_N128=t["ratio_lazypref_process_N128"],
                reuse_N32=t["ratio_reuse_process_N32"],
                reuse_N128=t["ratio_reuse_process_N128"],
                v4_N32=t["ratio_v4_process_N32"],
                v4_N128=t["ratio_v4_process_N128"],
                reused_buckets_N32=t["reused_median"]["b163_reuse_N32"],
                reused_buckets_N128=t["reused_median"]["b163_reuse_N128"],
            ),
            evaluation=e,
            selection_20k_hybrid=dict(
                canonical_arm=can["arm"],
                canonical_width=can["width"],
                exact_canonical_match_rate=stb["exact_canonical_match_rate"],
                modal_width_agreement=stb["modal_width_agreement"],
            ),
            games=dict(
                V3_vs_V2_frozen32=g["V3_vs_V2_frozen32"]["per_lane"][lane],
                V2hybrid_vs_V2_frozen32=g["V2hybrid_vs_V2_frozen32"]["per_lane"][lane],
                V4_frozen_vs_V2_frozen32=g["V4_frozen_vs_V2_frozen32"]["per_lane"][
                    lane
                ],
                V4_rep_vs_V2_frozen32_23=g["V4_rep_vs_V2_frozen32_23"]["per_lane"][
                    lane
                ],
                V2hybrid_rep_vs_V2_rep_23=g["V2hybrid_rep_vs_V2_rep_23"]["per_lane"][
                    lane
                ],
            ),
        )
        if is_rep:
            rec["repair"] = dict(
                c03_stage1=c03[lane],
                c04_stage2=c04[lane],
                c06_test=ev["repair8"][lane],
                own_ref_diag_only=(ev.get("segregated_own_evaluator_diagnostic") or {})
                .get("lanes", {})
                .get(lane),
            )
        lanes[lane] = rec

    out = dict(
        schema="origin163_lanes/v1",
        count=len(lanes),
        repair8=list(E.REPAIR8),
        large12=list(E.LARGE12),
        lanes=lanes,
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "LANES163.json", out)
    print("LANES163", len(lanes), "lanes written", flush=True)


if __name__ == "__main__":
    main()
