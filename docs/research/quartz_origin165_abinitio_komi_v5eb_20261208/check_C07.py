#!/usr/bin/env python3
"""Independent verification of Origin165 C07 (Ab-Initio Gen 0..3 held-out test eval + B=20,000 Holm stability)."""

import json
import sys

import common165 as C
import engine165 as E


def main():
    sel = C.read(E.RUN / "learning165" / "SELECTION165.json")
    ab = C.read(E.RUN / "learning165" / "ABINITIO_EVAL165.json")
    problems = []

    e4 = sel["identity_E4"]
    if e4["decisions"] != 1165824 or e4["mismatches"] != 0 or e4["lanes"] != 23:
        problems.append("identity_E4")
    if sel["delta"] != 0.010 or sel["alpha"] != 0.05 or sel["replicate_seeds"] != 32:
        problems.append("protocol_params")
    if sorted(ab["lanes"]) != sorted(E.ABINITIO8_165):
        problems.append("abinitio_lanes_mismatch")

    # Audit frozen P7 (Ab-Initio Gen 3 < Gen 0 with u95_diff < 0 and >=2.0x fanout cut)
    d8 = ab["macro_diffs"]["w8_N32_g3_minus_g0"]
    d16 = ab["macro_diffs"]["w16_N32_g3_minus_g0"]
    f8 = ab["fanout_N32_reduction"]["w8"]
    f16 = ab["fanout_N32_reduction"]["w16"]
    p7 = bool(
        d8["value"] < 0.0
        and d8["upper95_one_sided"] < 0.0
        and d16["value"] < 0.0
        and d16["upper95_one_sided"] < 0.0
        and f8["reduction_factor"] >= 2.0
        and f16["reduction_factor"] >= 2.0
    )

    # Audit frozen P11 (23/23 lanes exact under B=20,000 Holm with E4 = 0/1,165,824)
    s_hyb_20k = sel["summary"]["hybrid"]["20000"]
    p11 = bool(
        s_hyb_20k["lanes_100pct_width_stable"] == 23
        and s_hyb_20k["mean_width_flip_rate"] == 0.0
        and e4["mismatches"] == 0
    )

    # Audit go9_cn CLS follow-up static metrics
    cls = ab["go9_cn_cls_followup"]["arms"]
    cls_checks = dict(
        w8_ce_improved=cls["repaired_evb_w8"]["ce_vs_repaired_prior"]
        < cls["frozen_teacher_w8"]["ce_vs_repaired_prior"],
        w16_ce_improved=cls["repaired_evb_w16"]["ce_vs_repaired_prior"]
        < cls["frozen_teacher_w16"]["ce_vs_repaired_prior"],
        w8_midpass_improved=cls["repaired_evb_w8"]["midgame_pass_top1"]
        <= cls["frozen_teacher_w8"]["midgame_pass_top1"],
        w16_midpass_improved=cls["repaired_evb_w16"]["midgame_pass_top1"]
        <= cls["frozen_teacher_w16"]["midgame_pass_top1"],
        w8_parity_improved=cls["repaired_evb_w8"]["parity_err_vs_regen"]
        < cls["frozen_teacher_w8"]["parity_err_vs_regen"],
        w16_parity_improved=cls["repaired_evb_w16"]["parity_err_vs_regen"]
        < cls["frozen_teacher_w16"]["parity_err_vs_regen"],
    )

    out = dict(
        stage="C07",
        identity_E4=e4,
        selection_summary=sel["summary"],
        abinitio_macro_diffs=ab["macro_diffs"],
        abinitio_macro_trajectories=ab["macro_trajectories"],
        abinitio_fanout_reduction=ab["fanout_N32_reduction"],
        frozen_w32_macro=ab["frozen_w32_macro"],
        go9_cn_cls_checks=cls_checks,
        go9_cn_cls_arms=cls,
        predictions=dict(P7=p7, P11=p11),
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C07_CHECK.json", out)
    print(
        "C07_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                preds=out["predictions"],
                w8_d32=round(d8["value"], 5),
                w16_d32=round(d16["value"], 5),
                fo_w8=round(f8["reduction_factor"], 2),
                fo_w16=round(f16["reduction_factor"], 2),
                hyb20k_100pct=s_hyb_20k["lanes_100pct_width_stable"],
                cls_checks=cls_checks,
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
