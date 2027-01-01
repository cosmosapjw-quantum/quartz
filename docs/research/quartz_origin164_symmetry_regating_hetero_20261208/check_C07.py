#!/usr/bin/env python3
"""Independent verification of Origin164 C07 (CLS small-NN impact evaluation + B=20,000 Holm 32-seed stability)."""

import json
import sys

import common164 as C
import engine164 as E


def main():
    sel = C.read(E.RUN / "learning164" / "SELECTION164.json")
    imp = C.read(E.RUN / "learning164" / "IMPACT_EVAL164.json")
    problems = []

    e4 = sel["identity_E4"]
    if e4["decisions"] != 1165824 or e4["mismatches"] != 0 or e4["lanes"] != 23:
        problems.append("identity_E4")
    if sel["delta"] != 0.010 or sel["alpha"] != 0.05 or sel["replicate_seeds"] != 32:
        problems.append("protocol_params")

    if sorted(imp["lanes"].keys()) != sorted(E.REPAIR8_164):
        problems.append("impact_lanes_mismatch")

    agg = imp["aggregate"]
    ce_w8_ok = (
        agg["repaired_evb_w8"]["mean_ce_vs_repaired_prior"]
        < agg["frozen_teacher_w8"]["mean_ce_vs_repaired_prior"]
    )
    ce_w16_ok = (
        agg["repaired_evb_w16"]["mean_ce_vs_repaired_prior"]
        < agg["frozen_teacher_w16"]["mean_ce_vs_repaired_prior"]
    )
    bias_w8_ok = (
        agg["repaired_evb_w8"]["mean_parity_bias_l1"]
        < agg["frozen_teacher_w8"]["mean_parity_bias_l1"]
    )
    bias_w16_ok = (
        agg["repaired_evb_w16"]["mean_parity_bias_l1"]
        < agg["frozen_teacher_w16"]["mean_parity_bias_l1"]
    )
    fo_w8_ok = (
        agg["repaired_evb_w8"]["mean_fanout_N32"]
        < agg["frozen_teacher_w8"]["mean_fanout_N32"]
    )
    fo_w16_ok = (
        agg["repaired_evb_w16"]["mean_fanout_N32"]
        < agg["frozen_teacher_w16"]["mean_fanout_N32"]
    )

    s_hyb_20k = sel["summary"]["hybrid"]["20000"]
    p5b = bool(
        s_hyb_20k["mean_width_flip_rate"] <= 0.01
        and s_hyb_20k["lanes_ge90pct_width_stable"] >= 22
        and e4["mismatches"] == 0
    )

    out = dict(
        stage="C07",
        identity_E4=e4,
        selection_summary=sel["summary"],
        impact_aggregate=agg,
        impact_checks=dict(
            ce_improved_both_widths=bool(ce_w8_ok and ce_w16_ok),
            bias_improved_both_widths=bool(bias_w8_ok and bias_w16_ok),
            fanout_improved_both_widths=bool(fo_w8_ok and fo_w16_ok),
        ),
        predictions=dict(
            P5b=p5b,
            P5a_static_part=bool(ce_w8_ok and ce_w16_ok and bias_w8_ok and bias_w16_ok),
        ),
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
                impact_checks=out["impact_checks"],
                hyb_20k=s_hyb_20k,
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
