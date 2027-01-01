#!/usr/bin/env python3
"""Independent check of C07 (R05 E2-E4, students under the rules): E4 identity recounted from the raw arrays against
the Origin161 C07 decisions; pooled point estimates (narrow L gap, KS - L, KSW - L, upward widths) recomputed as
lane means -> family means -> six-family mean; the deploy choice of each lane re-derived from the certification table
(smallest validated width below 32, ties broken KSW > KS > LW > L); predictions P6 (E4 part), P7 and P8."""

import json

import numpy as np

import common162 as C
import engine162 as E

SEEDS = (1595101, 1595103, 1595107)
PREFERENCE = ("KSW", "KS", "LW", "L")


def macro(per_lane):
    fam = {}
    for lane, v in per_lane.items():
        fam.setdefault(E.family(lane), []).append(v)
    return float(np.mean([np.mean(v) for v in fam.values()]))


def main():
    st = C.read(E.RUN / "learning162" / "STUDENTS162.json")
    problems = []
    decisions = mismatches = 0
    points = {}
    for lane in E.lanes():
        meta = C.read(E.RUN / "learning162" / "frontier162" / f"{lane}.json")
        a = np.load(E.RUN / "learning162" / "frontier162" / f"{lane}.npz")
        old_meta = C.read(E.OUT161 / "frontier161" / f"{lane}.json")
        old = np.load(E.OUT161 / "frontier161" / f"{lane}.npz")
        names = meta["models"]
        # the engine's move: the report's `last` field except where the engine overrode the visit rule, where every
        # other rule returns the engine's move (C07 correction; recomputed here independently of analysis162)
        native = {}
        for split in ("cal", "test"):
            ov = a[f"{split}__overridden"]
            native[f"{split}__chosen"] = np.where(
                ov, a[f"{split}__chosen_q"], a[f"{split}__chosen_last"]
            )
            native[f"{split}__regret"] = np.where(
                ov, a[f"{split}__regret_q"], a[f"{split}__regret_last"]
            )
            for i, name in enumerate(old_meta["models"]):
                mine = native[f"{split}__chosen"][names.index(name)]
                decisions += mine.size
                mismatches += int((mine != old[f"{split}__chosen"][i]).sum())

        def reg(rule, arm, h, j):
            array = (
                native["test__regret"] if rule == "last" else a[f"test__regret_{rule}"]
            )
            return np.mean(
                [array[names.index(f"{arm}_w{h}_s{s}"), j].mean() for s in SEEDS]
            )

        for rule in ("last", "prior", "hybrid"):
            for j, n in enumerate((32, 128)):
                base32 = reg(rule, "L", 32, j)
                points.setdefault((rule, "Lnarrow", n), {})[lane] = np.mean(
                    [reg(rule, "L", h, j) - base32 for h in (2, 4, 8)]
                )
                for arm in ("KS", "KSW", "LW"):
                    points.setdefault((rule, arm, n), {})[lane] = np.mean(
                        [reg(rule, arm, h, j) - reg(rule, "L", h, j) for h in (2, 4, 8)]
                    )
                for h in (64, 128):
                    points.setdefault((rule, f"w{h}", n), {})[lane] = (
                        reg(rule, "L", h, j) - base32
                    )
    out = dict(E4=dict(decisions=decisions, mismatches=mismatches))
    if (
        st["identity_E4"]["mismatches"] != mismatches
        or st["identity_E4"]["decisions"] != decisions
    ):
        problems.append("E4 count")
    for (rule, what, n), per in sorted(points.items()):
        value = macro(per)
        key = {
            "Lnarrow": f"Lnarrow_2-8_N{n}",
            "KS": f"KS_2-8_N{n}",
            "KSW": f"KSW_2-8_N{n}",
            "LW": f"LW_2-8_N{n}",
        }.get(what)
        ref = (
            st["rules"][rule]["pooled"][key]["value"]
            if key
            else st["rules"][rule]["upward_vs_L32"][f"{what}_N{n}"]["value"]
        )
        if abs(value - ref) > 1e-12:
            problems.append(("point", rule, what, n))
        out[f"{rule}_{what}_N{n}"] = value
    for rule in ("last", "prior", "hybrid"):
        for lane, v in st["rules"][rule]["per_lane"].items():
            cert = v["certification"]
            best = min(
                (
                    cert[arm]["selected"] if cert[arm]["validated"] else 32,
                    PREFERENCE.index(arm),
                    arm,
                )
                for arm in PREFERENCE
            )
            want = dict(arm=best[2] if best[0] < 32 else "L", width=best[0])
            if want != v["deploy"]:
                problems.append(("deploy", rule, lane))
        out[f"{rule}_deploy_widths"] = sorted(
            v["deploy"]["width"] for v in st["rules"][rule]["per_lane"].values()
        )
    out["P6_E4"] = mismatches == 0
    out["P7"] = out["hybrid_Lnarrow_N32"] <= 0.75 * out["last_Lnarrow_N32"]
    out["P8"] = (
        out["hybrid_KS_N32"] < out["last_KS_N32"]
        and out["hybrid_KSW_N32"] < out["last_KSW_N32"]
    )
    final = dict(stage="C07", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C07_CHECK.json", final)
    print("C07_CHECK", json.dumps(dict(passed=not problems, problems=problems)))
    print(json.dumps(out, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
