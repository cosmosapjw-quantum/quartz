#!/usr/bin/env python3
"""Independent verification of Origin165 C06 (post-repair 23-lane 5-rule evaluation + segregated 8-engine probe)."""

import json
import sys

import numpy as np

import common165 as C
import engine165 as E


def main():
    ev = C.read(E.RUN / "learning165" / "EVAL165_SUMMARY.json")
    ext = C.read(E.RUN / "external165" / "HETERO_PROBE165.json")
    regen = C.read(E.RUN / "regen165" / "REGEN165_SUMMARY.json")
    cn_mid_cut = {"go9_cn": 55, "go13_cn": 110}
    problems = []

    max_fan_cn2 = 0.0
    max_mid_pass_cn2 = 0.0
    max_parity_err_cn2 = 0.0
    max_fan_16 = 0.0
    for lane in E.lanes():
        meta = C.read(E.RUN / "learning165" / "eval165" / f"{lane}.json")
        npz = E.RUN / "learning165" / "eval165" / f"{lane}.npz"
        if (
            E.sha(npz) != meta["npz_sha256"]
            or not meta["override_correction_applied_natively"]
        ):
            problems.append(f"{lane}:meta_or_sha")
        a = np.load(npz)
        for sp in ("cal", "test"):
            ov = a[f"{sp}__overridden"]
            if (
                ov.any()
                and not (
                    a[f"{sp}__chosen_last"][ov] == a[f"{sp}__chosen_prior"][ov]
                ).all()
            ):
                problems.append(f"{lane}:{sp}:override_not_applied")
        if lane in E.REPAIR16:
            kr = meta["models"].index("repaired")
            fan = float((a["test__top"][kr, 0] <= 1).mean())
            max_fan_16 = max(max_fan_16, fan)
            if abs(fan - ev["repair16"][lane]["repaired_fanout_N32"]) > 1e-9:
                problems.append(f"{lane}:fanout_mismatch")
        if lane in E.REPAIR_CN2_165:
            kr = meta["models"].index("repaired")
            fan = float((a["test__top"][kr, 0] <= 1).mean())
            max_fan_cn2 = max(max_fan_cn2, fan)
            plys = np.asarray(meta["test_plys"])
            mid_mask = plys < cn_mid_cut[lane]
            mp = float(a["test__pass_top1"][kr, 0][mid_mask].mean())
            max_mid_pass_cn2 = max(max_mid_pass_cn2, mp)
            rv = a["test__raw_value"][kr, 0]
            v0 = float(rv[plys % 2 == 0].mean())
            v1 = float(rv[plys % 2 == 1].mean())
            eq0 = float(regen["lanes"][lane]["train"]["val_mean_p0"])
            eq1 = float(regen["lanes"][lane]["train"]["val_mean_p1"])
            perr = max(abs(v0 - eq0), abs(v1 - eq1))
            max_parity_err_cn2 = max(max_parity_err_cn2, perr)

    if ev["frozen_identity_vs_origin162"]["mismatches"] != 0:
        problems.append("frozen_identity_vs_origin162")
    if ev["inherited_repair14_identity_vs_origin164"]["mismatches"] != 0:
        problems.append("inherited_repair14_identity_vs_origin164")
    if (
        not ext.get("diagnostic_only")
        or len(ext.get("engines_used", [])) != 8
        or len(ext.get("families_covered", [])) != 6
    ):
        problems.append("external_probe_coverage_or_segregation")
    if ev["segregated_own_evaluator_diagnostic"] is None:
        problems.append("missing_own_ref_diag")

    # Audit frozen predictions P3 and P6
    p3 = bool(
        max_fan_cn2 < 0.20 and max_mid_pass_cn2 < 0.05 and max_parity_err_cn2 <= 0.15
    )
    e32 = ev["rules_repaired16_23"]["eb_vs_last_N32"]
    e128 = ev["rules_repaired16_23"]["eb_vs_last_N128"]
    h32 = ev["rules_repaired16_23"]["hybrid_vs_last_N32"]
    h128 = ev["rules_repaired16_23"]["hybrid_vs_last_N128"]
    worst_eb_fam = max(max(e32["families"].values()), max(e128["families"].values()))
    p6 = bool(
        e32["value"] < -0.0055
        and e32["ci95"][1] < 0.0
        and e128["ci95"][1] <= 0.002
        and worst_eb_fam <= 0.002
    )

    out = dict(
        stage="C06",
        frozen_identity_vs_origin162=ev["frozen_identity_vs_origin162"],
        inherited_repair14_identity_vs_origin164=ev[
            "inherited_repair14_identity_vs_origin164"
        ],
        p3_max_fanout_cn2_N32=max_fan_cn2,
        p3_max_midgame_pass_cn2=max_mid_pass_cn2,
        p3_max_parity_err_cn2=max_parity_err_cn2,
        max_fanout_repair16_N32=max_fan_16,
        repair_cn2_165=ev["repair_cn2_165"],
        eb_vs_last_N32=e32,
        eb_vs_last_N128=e128,
        hybrid_vs_last_N32=h32,
        hybrid_vs_last_N128=h128,
        repaired_eb_vs_frozen_last_N32=ev["rules_repaired16_23"][
            "repaired_eb_vs_frozen_last_N32"
        ],
        repaired_eb_vs_frozen_last_N128=ev["rules_repaired16_23"][
            "repaired_eb_vs_frozen_last_N128"
        ],
        external_probe_segregated=dict(
            diagnostic_only=True,
            engines_used=ext["engines_used"],
            families_covered=ext["families_covered"],
            aggregate=ext["aggregate"],
        ),
        own_ref_diag_present=True,
        predictions=dict(P3=p3, P6=p6),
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
                cn2_fo=round(max_fan_cn2, 4),
                cn2_midp=round(max_mid_pass_cn2, 4),
                cn2_perr=round(max_parity_err_cn2, 4),
                eb32=round(e32["value"], 5),
                eb128_u95=round(e128["ci95"][1], 5),
                ext_delta=round(ext["aggregate"]["repaired_gain_V5eb_minus_V2"], 4),
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
