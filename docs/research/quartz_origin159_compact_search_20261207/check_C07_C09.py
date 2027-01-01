#!/usr/bin/env python3
"""C07, C08 and C09 checks: read the analysis, timing, regime, games and review outputs.

usage: check_C07_C09.py C07|C08|C09
C07: evaluation completeness, M1/M2 decisions, target arms, R08 audit, width timing against
     the R01 prediction c_it(h)/c_it(32) ~ 1 - s_f(32)(1 - h/32).
C08: interleaved kernel timing (paired ratios), regime-typed CPU panel pass/fail.
C09: terminal games (M3), censoring, independent recomputation verdict.
"""

import json
import sys

import numpy as np

import common159 as C

RUN = C.RUN
OUT = RUN / "learning159"
FAM = lambda l: (
    "chess"
    if l.startswith("chess")
    else "gomoku"
    if l.startswith("gomoku") or l == "rapfi15"
    else "go"
    if l.startswith("go")
    else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[l]
)


def c07():
    a = C.read(OUT / "ANALYSIS159.json")
    t = C.read(RUN / "timing159/width/TIMING159.json")
    r01 = C.read(C.D / "R01_CHECK.json")["measured_forward_share"]
    pred, meas = {}, {}
    for lane, s in t["lanes"].items():
        sf = r01[lane]["transposed"]["forward_share"]
        for h in (2, 4, 8, 16):
            pred.setdefault(f"w{h}", {})[lane] = 1 - sf * (1 - h / 32)
            meas.setdefault(f"w{h}", {})[lane] = float(
                np.exp(np.mean(s["log_ratio_slope"][f"w{h}"]))
            )

    def macro(d):
        fam = {}
        for lane, v in d.items():
            fam.setdefault(FAM(lane), []).append(v)
        return float(np.mean([np.mean(v) for v in fam.values()]))

    r01_test = {
        w: dict(
            predicted_macro=macro(pred[w]),
            measured_macro=macro(meas[w]),
            measured_ci95=t["macro"]["log_ratio_slope"][w]["ci95"],
            lanes_measured_below_floor=sum(
                meas[w][l] < 1 - r01[l]["transposed"]["forward_share"] - 0.02
                for l in meas[w]
            ),
        )
        for w in pred
    }
    lanes = a["lanes"]
    value = dict(
        stage="C07",
        lanes=len(lanes),
        m1={
            w: {
                k: a["M1_equal_iterations_vs_w32_student"][w][k]
                for k in ("32", "128", "pass_M1")
            }
            for w in a["M1_equal_iterations_vs_w32_student"]
        },
        m2={
            w: a["M2_equal_cpu_vs_w32_student"][w]
            for w in a["M2_equal_cpu_vs_w32_student"]
        },
        students_vs_frozen32=a["students_vs_frozen32"],
        target_arms=a["target_arms"],
        r08=a["R08_audit"],
        width_timing=dict(
            macro=t["macro"],
            load_at_start=t["load_at_start"],
            load_at_end=t["load_at_end"],
        ),
        r01_prediction_test=r01_test,
    )
    value["pass"] = bool(len(lanes) == 23 and a["R08_audit"]["violations"] == 0)
    return value


def c08():
    k = C.read(RUN / "timing159/kernel/TIMING159.json")
    g = C.read(RUN / "regime159/REGIME159.json")
    value = dict(
        stage="C08",
        kernel=dict(
            macro=k["macro"],
            iterations_exact=all(s["iterations_exact"] for s in k["lanes"].values()),
            load_at_start=k["load_at_start"],
            load_at_end=k["load_at_end"],
            lanes={
                l: dict(c_iter_ns=s["c_iter_ns"], bind_cpu_ns=s["bind_cpu_ns"])
                for l, s in k["lanes"].items()
            },
        ),
        regime=g["summary"],
        regime_budgets=C.read(RUN / "regime159/REGIME_BUDGETS159.json")["rule"],
    )
    value["pass"] = bool(value["kernel"]["iterations_exact"])
    value["regime_pass"] = {key: s["pass_"] for key, s in g["summary"].items()}
    return value


def c09():
    a = C.read(OUT / "ANALYSIS159.json")
    review = C.read(OUT / "REVIEW159.json")
    games = a["games"]
    value = dict(
        stage="C09",
        games=games,
        review=dict(
            max_point_discrepancy=review["max_point_discrepancy"],
            max_interval_endpoint_gap=review["max_interval_endpoint_gap"],
            verdict=review["verdict"],
        ),
        m3={k: v["m3_noninferior"] for k, v in games.items()},
    )
    value["pass"] = bool(review["max_point_discrepancy"] < 1e-9)
    return value


if __name__ == "__main__":
    stage = sys.argv[1]
    value = {"C07": c07, "C08": c08, "C09": c09}[stage]()
    C.write(RUN / f"pending_stage_drafts/{stage}_CHECK.json", value)
    print(stage + "_CHECK", json.dumps(value)[:3000], flush=True)
