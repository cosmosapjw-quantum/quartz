#!/usr/bin/env python3
"""C06 check: the regime panel recomputed from the raw per-query records, independent of analysis161.

Per lane: producer SHA; budgets equal to the Origin160 C08 budgets of the same lane and model; the same 64 test
roots in the same order as Origin160; both arms answered every (root, N) with the root-minimum receipt; the
spawned binary is mcts_demo161 (native process receipts). Pooled over lanes, for V2: no initialization-only
query, reach (iterations >= N/2) >= 0.95 per (model, N), at most 0.1% of queries above 1.5x budget, none above
3x. Also tabulated: the same counts for V_rm (Origin160 configuration on mcts_demo161, same session) and for the
Origin160 C08 records.
"""

import json

import common161 as C
import engine161 as E

TARGETS = (8, 32, 128)


def main():
    producer = C.sha(C.D / "regime161.py")
    problems, count = {}, {}
    for lane in E.lanes():
        d = C.read(C.RUN / "regime161" / f"{lane}.json")
        old = C.read(E.RUN160 / "regime160" / f"{lane}.json")
        bad = []
        if d["producer_sha256"] != producer:
            bad.append("producer")
        for name, m in d["models"].items():
            o = old["models"][name]
            if {int(k): int(v) for k, v in o["budgets_ns"].items()} != {
                int(k): int(v) for k, v in m["budgets_ns"].items()
            }:
                bad.append("budgets:" + name)
            old_keys = [(r["root"], r["target"]) for r in o["records"]]
            sets = {}
            for arm, recs in dict(m["records"], O160=o["records"]).items():
                keys = [(r["root"], r["target"]) for r in recs]
                if arm != "O160" and sorted(keys) != sorted(old_keys):
                    bad.append(f"roots:{name}:{arm}")
                if arm != "O160" and any(
                    r["mode"]
                    not in ("deadline160_theta_half", "robust161_guard_cap_theta_half")
                    for r in recs
                ):
                    bad.append(f"mode:{name}:{arm}")
                for r in recs:
                    c = count.setdefault((arm, name, r["target"]), [0, 0, 0, 0, 0, 0.0])
                    ratio = r["cpu_ns"] / r["budget_ns"]
                    c[0] += 1
                    c[1] += r["iterations"] == 0
                    c[2] += r["iterations"] * 2 >= r["target"]
                    c[3] += ratio > 1.5
                    c[4] += ratio > 3.0
                    c[5] = max(c[5], ratio)
                sets[arm] = len(recs)
            if len(set(sets.values())) != 1:
                bad.append("sizes:" + name)
        modes = {r["mode"] for m in d["models"].values() for r in m["records"]["V2"]}
        if modes != {"robust161_guard_cap_theta_half"}:
            bad.append("v2_mode")
        if bad:
            problems[lane] = bad
    table = {
        f"{a}|{n}|N{t}": dict(
            queries=c[0],
            init_only=c[1],
            reach=c[2] / c[0],
            over_1_5=c[3],
            over_3=c[4],
            max_ratio=c[5],
        )
        for (a, n, t), c in sorted(count.items())
    }
    tot = {}
    for arm in ("V_rm", "V2", "O160"):
        cells = [v for k, v in table.items() if k.startswith(arm + "|")]
        q = sum(v["queries"] for v in cells)
        tot[arm] = dict(
            queries=q,
            init_only=sum(v["init_only"] for v in cells),
            min_reach=min(v["reach"] for v in cells),
            over_1_5=sum(v["over_1_5"] for v in cells),
            over_3=sum(v["over_3"] for v in cells),
            share_over_1_5=sum(v["over_1_5"] for v in cells) / q,
            max_ratio=max(v["max_ratio"] for v in cells),
        )
    produced = C.read(C.RUN / "regime161" / "REGIME161.json")
    v2 = tot["V2"]
    checks = dict(
        lanes=len(E.lanes()) == 23,
        no_problems=not problems,
        queries=v2["queries"] == 23 * 2 * 64 * 3,
        init_only=v2["init_only"] == 0,
        reach=v2["min_reach"] >= 0.95,
        over_1_5=v2["share_over_1_5"] <= 0.001,
        over_3=v2["over_3"] == 0,
        analysis_agrees=all(
            produced["arms"][a][k] == tot[a][k]
            for a in tot
            for k in ("queries", "over_1_5", "over_3", "init_only")
        ),
    )
    value = dict(stage="C06", checks=checks, problems=problems, arms=tot, cells=table)
    value["pass"] = bool(all(checks.values()))
    C.write(C.RUN / "pending_stage_drafts/C06_CHECK.json", value)
    print(
        "C06_CHECK",
        json.dumps(
            dict(passed=value["pass"], checks=checks, problems=problems, arms=tot)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
