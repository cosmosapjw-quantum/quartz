#!/usr/bin/env python3
"""Independent verification of Origin163 C07 (B=20,000 Holm step-down & 32-seed stability)."""

import json
import sys

import common163 as C
import engine163 as E


def main():
    sel = C.read(E.RUN / "learning163" / "SELECTION163.json")
    problems = []
    e4 = sel["identity_E4"]
    if e4["decisions"] != 1165824 or e4["mismatches"] != 0 or e4["lanes"] != 23:
        problems.append("identity_E4")
    if sel["delta"] != 0.010 or sel["alpha"] != 0.05 or sel["replicate_seeds"] != 32:
        problems.append("protocol_params")
    s_last_2k = sel["summary"]["last"]["2000"]
    s_last_20k = sel["summary"]["last"]["20000"]
    s_hyb_2k = sel["summary"]["hybrid"]["2000"]
    s_hyb_20k = sel["summary"]["hybrid"]["20000"]
    p5a = bool(
        s_last_20k["mean_width_flip_rate"] < s_last_2k["mean_width_flip_rate"]
        and s_hyb_20k["mean_width_flip_rate"] < s_hyb_2k["mean_width_flip_rate"]
    )
    p5b = bool(s_hyb_20k["lanes_ge90pct_width_stable"] >= 21 and e4["mismatches"] == 0)
    out = dict(
        stage="C07",
        identity_E4=e4,
        summary=sel["summary"],
        predictions=dict(P5a=p5a, P5b=p5b),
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
                summary=sel["summary"],
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
