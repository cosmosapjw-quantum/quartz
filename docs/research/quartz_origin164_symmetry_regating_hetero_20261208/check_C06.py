#!/usr/bin/env python3
"""Independent verification of Origin164 C06 (post-repair 23-lane 5-rule evaluation + segregated external probe)."""

import json
import sys

import numpy as np

import common164 as C
import engine164 as E


def main():
    ev = C.read(E.RUN / "learning164" / "EVAL164_SUMMARY.json")
    ext = C.read(E.RUN / "external164" / "HETERO_PROBE164.json")
    problems = []

    max_fan_164 = 0.0
    max_fan_16 = 0.0
    max_abs_v_164 = 0.0
    for lane in E.lanes():
        meta = C.read(E.RUN / "learning164" / "eval164" / f"{lane}.json")
        npz = E.RUN / "learning164" / "eval164" / f"{lane}.npz"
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
        if lane in E.REPAIR8_164:
            kr = meta["models"].index("repaired")
            fan = float((a["test__top"][kr, 0] <= 1).mean())
            max_fan_164 = max(max_fan_164, fan)
            plys = np.asarray(meta["test_plys"])
            rv = a["test__raw_value"][kr, 0]
            mv = max(
                abs(float(rv[plys % 2 == 0].mean())),
                abs(float(rv[plys % 2 == 1].mean())),
            )
            max_abs_v_164 = max(max_abs_v_164, mv)

    if ev["frozen_identity_vs_origin162"]["mismatches"] != 0:
        problems.append("frozen_identity_vs_origin162")
    if ev["inherited_repair8_163_identity_vs_origin163"]["mismatches"] != 0:
        problems.append("inherited_repair8_163_identity_vs_origin163")
    if (
        not ext.get("diagnostic_only")
        or len(ext.get("engines_used", [])) != 8
        or len(ext.get("families_covered", [])) != 6
    ):
        problems.append("external_probe_coverage_or_segregation")

    # Audit frozen predictions P1a, P1b, P4a
    p1a = bool(max_fan_164 < 0.25 and max_fan_16 < 0.25)
    p1b = bool(max_abs_v_164 < 0.20)
    h32 = ev["rules_repaired16_23"]["hybrid_vs_last_N32"]
    h128 = ev["rules_repaired16_23"]["hybrid_vs_last_N128"]
    e32 = ev["rules_repaired16_23"]["eb_vs_last_N32"]
    e128 = ev["rules_repaired16_23"]["eb_vs_last_N128"]
    p4a = bool(
        h32["value"] < 0.0
        and h32["ci95"][1] < 0.0
        and max(max(h32["families"].values()), max(h128["families"].values())) <= 0.002
        and e32["value"] < 0.0
        and e32["ci95"][1] < 0.0
        and max(max(e32["families"].values()), max(e128["families"].values())) <= 0.002
    )

    out = dict(
        stage="C06",
        frozen_identity_vs_origin162=ev["frozen_identity_vs_origin162"],
        inherited_repair8_163_identity_vs_origin163=ev[
            "inherited_repair8_163_identity_vs_origin163"
        ],
        p1a_max_fanout_repair8_164_N32=max_fan_164,
        p1a_max_fanout_repair16_N32=max_fan_16,
        p1b_max_abs_parity_v_repair8_164=max_abs_v_164,
        repair_macro_N32=ev["repair_macro"]["N32"],
        hybrid_vs_last_N32=h32,
        hybrid_vs_last_N128=h128,
        eb_vs_last_N32=e32,
        eb_vs_last_N128=e128,
        eb_vs_hybrid_N32=ev["rules_repaired16_23"]["eb_vs_hybrid_N32"],
        external_probe_segregated=dict(
            diagnostic_only=True,
            engines_used=ext["engines_used"],
            families_covered=ext["families_covered"],
            aggregate=ext["aggregate"],
        ),
        own_ref_diag_present=ev["segregated_own_evaluator_diagnostic"] is not None,
        predictions=dict(P1a=p1a, P1b=p1b, P4a=p4a),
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
                p1a_max_fo_164=round(max_fan_164, 4),
                p1b_max_v=round(max_abs_v_164, 4),
                hyb32=round(h32["value"], 5),
                eb32=round(e32["value"], 5),
                ext_delta=round(ext["aggregate"]["repaired_gain_V4_minus_V2"], 4),
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
