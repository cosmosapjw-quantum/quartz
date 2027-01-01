#!/usr/bin/env python3
"""Independent check of the C08 gate (R08): every criterion re-derived from the raw receipts, not from gate162's
intermediate values, and compared with DEPLOY162_C08.json.

G1 from the build receipt and the test log; G2/G7 from the C02 panel files (recounted) and the C07 E4 count; G3 from the
frontier arrays (engine move as baseline; macro point and the family points recomputed; the interval read from
FROZEN162.json); G4 from the regime records (recounted); G5 from TIMING162.json; student CPU ratios recomputed as
seed-mean point ratios. Writes pending_stage_drafts/C08_CHECK.json."""

import json
import re
import struct

import numpy as np

import common162 as C
import engine162 as E

SEEDS = (1595101, 1595103, 1595107)


def macro_point(per_lane):
    fam = {}
    for lane, v in per_lane.items():
        fam.setdefault(E.family(lane), []).append(v)
    f = {k: float(np.mean(v)) for k, v in fam.items()}
    return float(np.mean(list(f.values()))), f


def main():
    dep = C.read(E.RUN / "deploy162" / "DEPLOY162_C08.json")
    problems, out = [], {}
    b = C.read(E.RUN / "native162" / "BUILD162_C08.json")
    log = (E.RUN / "logs" / "libtest162_c08.log").read_text()
    res = re.findall(
        r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored", log
    )
    failed = sum(int(r[2]) for r in res)
    g1 = (
        b["build_exit"] == 0
        and b["test_exit"] == 0
        and failed == 0
        and b["head_published"]
        and b["sha256"]
        == C.read(E.RUN / "native162" / "BUILD162.json")["sha256"]
        == C.sha(E.RUN / "native162" / "mcts_demo162_c08")
    )
    out["G1"] = dict(
        pass_=g1,
        passed=sum(int(r[1]) for r in res),
        failed=failed,
        ignored=sum(int(r[3]) for r in res),
        sha256=b["sha256"],
        head=b["head"],
    )
    t = C.read(C.D / "C02_CHECK.json")["panel"]["totals"]
    e4 = C.read(C.D / "C07_CHECK.json")["checks"]["E4"]
    q = t["queries"]
    out["G2"] = dict(
        lazy=t["I1"] == q
        and t["replay_lazy"] == t["replay_n"] == t["replay_control"]
        and e4["mismatches"] == 0,
        rules=all(t[k] == q for k in ("I2", "I3", "I4", "I6"))
        and e4["mismatches"] == 0,
        V3=all(t[k] == q for k in ("I1", "I4", "I5")) and e4["mismatches"] == 0,
    )
    out["G7"] = t["I2"] == q
    fz = C.read(E.RUN / "learning162" / "FROZEN162.json")["effects"]
    g3 = {}
    for rule in ("hybrid", "prior"):
        worst = -1.0
        for n_index, n in enumerate((32, 128)):
            per = {}
            for lane in E.lanes():
                meta = C.read(E.RUN / "learning162" / "frontier162" / f"{lane}.json")
                a = np.load(E.RUN / "learning162" / "frontier162" / f"{lane}.npz")
                k = meta["models"].index("frozen")
                ov = a["test__overridden"][k][n_index]
                base = np.where(
                    ov,
                    a["test__regret_q"][k][n_index],
                    a["test__regret_last"][k][n_index],
                )
                per[lane] = float((a[f"test__regret_{rule}"][k][n_index] - base).mean())
            point, fam = macro_point(per)
            if abs(point - fz[f"{rule}_N{n}"]["value"]) > 1e-12:
                problems.append(("G3 point", rule, n))
            worst = max(worst, max(fam.values()))
        a32, a128 = fz[f"{rule}_N32"], fz[f"{rule}_N128"]
        g3[rule] = bool(
            a32["value"] < 0
            and a32["ci95"][1] < 0
            and a128["ci95"][1] <= 0.002
            and worst <= 0.002
        )
        out[f"G3_{rule}"] = dict(
            pass_=g3[rule], worst_family_point=worst, N32=a32["ci95"], N128=a128["ci95"]
        )
    over = {"V2": [0, 0, 0], "V3": [0, 0, 0]}
    for f in sorted((E.RUN / "regime162").glob("*.json")):
        if f.name == "REGIME162.json":
            continue
        for m in C.read(f)["models"].values():
            for arm in ("V2", "V3"):
                for r in m["records"][arm]:
                    over[arm][0] += 1
                    over[arm][1] += r["cpu_ns"] > 1.5 * r["budget_ns"]
                    over[arm][2] += r["cpu_ns"] > 3.0 * r["budget_ns"]
    out["G4"] = dict(
        pass_=over["V3"][1] / over["V3"][0] <= over["V2"][1] / over["V2"][0]
        and over["V3"][2] == 0,
        counts=over,
    )
    tm = C.read(E.RUN / "timing162" / "TIMING162.json")["ratios"]
    out["G5"] = dict(
        lazy=tm["lazy_process_N32"]["ci95"][0] >= 1
        and tm["lazy_process_N128"]["ci95"][0] >= 1,
        V3=tm["v3_process_N32"]["ci95"][0] >= 1
        and tm["v3_process_N128"]["ci95"][0] >= 1,
    )
    expect = dict(
        lazy=dict(
            G1=g1,
            G2=out["G2"]["lazy"],
            G4=out["G4"]["pass_"],
            G5=out["G5"]["lazy"],
            G7=out["G7"],
        ),
        hybrid=dict(
            G1=g1, G2=out["G2"]["rules"], G3=g3["hybrid"], G6=None, G7=out["G7"]
        ),
        prior=dict(G1=g1, G2=out["G2"]["rules"], G3=g3["prior"], G6=None, G7=out["G7"]),
        V3=dict(
            G1=g1,
            G2=out["G2"]["V3"],
            G3=g3["hybrid"],
            G4=out["G4"]["pass_"],
            G5=out["G5"]["V3"],
            G6=None,
            G7=out["G7"],
        ),
    )
    for s, crit in expect.items():
        got = dep["subjects"][s]["criteria"]
        if {k: got.get(k) for k in crit} != crit:
            problems.append(("criteria", s))
    out["levels"] = {s: dep["subjects"][s]["level"] for s in expect}
    kap = {}
    for lane, v in dep["students"].items():
        if v["level"] == "D0":
            continue
        meta = C.read(E.RUN / "learning162" / "frontier162" / f"{lane}.json")
        a = np.load(E.RUN / "learning162" / "frontier162" / f"{lane}.npz")
        ch = v["choice"]
        names = meta["models"]
        s_idx = [names.index(f"{ch['arm']}_w{ch['width']}_s{s}") for s in SEEDS]
        r_idx = [names.index(f"L_w32_s{s}") for s in SEEDS]
        cpu = a["test__cpu_ns"][:, 1, :].astype(float)
        ratio = float(cpu[s_idx].mean(0).sum() / cpu[r_idx].mean(0).sum())
        kap[lane] = ratio
        if abs(ratio - v["kappa_student_over_L32"]["N128"]["ratio"]) > 1e-12:
            problems.append(("kappa", lane))
        if (ratio < 0.95) != v["criteria"]["cpu_saving"]:
            problems.append(("saving", lane))
    out["kappa_N128"] = kap
    out["student_levels"] = dep["student_levels"]
    final = dict(stage="C08", checks=out, problems=problems, **{"pass": not problems})
    C.write(C.RUN / "pending_stage_drafts" / "C08_CHECK.json", final)
    print(
        "C08_CHECK",
        json.dumps(
            dict(
                passed=not problems,
                problems=problems,
                levels=out["levels"],
                students=out["student_levels"],
            )
        ),
    )


if __name__ == "__main__":
    main()
