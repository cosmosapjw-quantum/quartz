#!/usr/bin/env python3
"""Independent verification of Origin163 C06 (post-repair 23-lane evaluation & Item 4 q vs prior at n*<=1)."""

import json
import sys

import numpy as np

import common163 as C
import engine163 as E


def main():
    ev = C.read(E.RUN / "learning163" / "EVAL163_SUMMARY.json")
    problems = []
    # Verify all 23 raw eval163 .npz files and override correction
    fz_mism = 0
    max_fan_recomp = 0.0
    for lane in E.lanes():
        meta = C.read(E.RUN / "learning163" / "eval163" / f"{lane}.json")
        npz = E.RUN / "learning163" / "eval163" / f"{lane}.npz"
        if (
            E.sha(npz) != meta["npz_sha256"]
            or not meta["override_correction_applied_natively"]
        ):
            problems.append(f"{lane}:meta_or_sha")
        a = np.load(npz)
        # Verify override correction: wherever overridden==True, chosen_last == chosen_prior
        for sp in ("cal", "test"):
            ov = a[f"{sp}__overridden"]
            if (
                ov.any()
                and not (
                    a[f"{sp}__chosen_last"][ov] == a[f"{sp}__chosen_prior"][ov]
                ).all()
            ):
                problems.append(f"{lane}:{sp}:override_not_applied")
        if lane in E.REPAIR8:
            kr = meta["models"].index("repaired")
            fan = float((a["test__top"][kr, 0] <= 1).mean())
            max_fan_recomp = max(max_fan_recomp, fan)
            if abs(fan - ev["repair8"][lane]["repaired_fanout_N32"]) > 1e-9:
                problems.append(f"{lane}:fanout_mismatch")
    if ev["frozen_identity_vs_origin162"]["mismatches"] != 0:
        problems.append("frozen_identity_vs_origin162")

    # Audit frozen predictions P1a, P1b, P4a, P4b (never move thresholds!)
    p1a = bool(max_fan_recomp < 0.25)
    r32 = ev["repair_macro"]["N32"]
    p1b = bool(r32["value"] <= -0.005 and max(r32["families"].values()) <= 0.002)
    h32 = ev["rules_repaired23"]["hybrid_vs_last_N32"]
    h128 = ev["rules_repaired23"]["hybrid_vs_last_N128"]
    p4a = bool(
        h32["value"] < 0.0
        and h32["ci95"][1] < 0.0
        and max(max(h32["families"].values()), max(h128["families"].values())) <= 0.002
    )
    item4 = ev["item4_q_vs_prior_repaired23"]
    p4b = bool(
        item4["unconditional_top1_contribution_N32"]["value"] >= -0.002
        and item4["conditional_macro_active_families_N32"] >= -0.002
    )

    out = dict(
        stage="C06",
        frozen_identity_vs_origin162=ev["frozen_identity_vs_origin162"],
        p1a_max_fanout_N32=max_fan_recomp,
        p1b_repair_macro_N32=r32,
        p4a_repaired23_hybrid_N32=h32,
        p4a_repaired23_hybrid_N128=h128,
        p4b_item4_n_le_1=dict(
            unconditional_macro_N32=item4["unconditional_top1_contribution_N32"],
            conditional_macro_active_families_N32=item4[
                "conditional_macro_active_families_N32"
            ],
            by_family_N32=item4["conditional_by_family_N32"],
        ),
        predictions=dict(P1a=p1a, P1b=p1b, P4a=p4a, P4b=p4b),
        segregated_own_evaluator_diagnostic_present=ev[
            "segregated_own_evaluator_diagnostic"
        ]
        is not None,
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C06_CHECK.json", out)
    print(
        "C06_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                preds=out["predictions"],
                p1a_max_fan=round(max_fan_recomp, 4),
                p1b_val=round(r32["value"], 5),
                p4a_val=round(h32["value"], 5),
                p4b_uncond=round(
                    item4["unconditional_top1_contribution_N32"]["value"], 5
                ),
                p4b_cond=round(item4["conditional_macro_active_families_N32"], 5),
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
