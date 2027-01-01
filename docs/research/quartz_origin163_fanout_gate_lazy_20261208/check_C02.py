#!/usr/bin/env python3
"""Independent verification of Origin163 C02 identity panels (R04 I1-I7) and targeted Rust tests."""

import json
import re
import sys

import numpy as np

import common163 as C
import engine163 as E

IN = E.RUN / "identity163"
STATS = (
    "moves",
    "visits",
    "q",
    "prior",
    "root_value",
    "iterations",
    "evaluator_calls",
    "tt_slots",
)
DECISION = ("chosen", "offpath", "retired")


def rule(rec, name):
    prior = {m: p for m, p in rec["prior"]}
    rows = [
        (m, v, q, prior.get(m, 0.0))
        for m, v, q in zip(rec["moves"], rec["visits"], rec["q"])
    ]
    top = max(r[1] for r in rows)
    tied = [r for r in rows if r[1] == top]
    if name == "hybrid":
        name = "q" if top >= 2 else "prior"
    if name == "prior":
        return min(tied, key=lambda r: (-r[3], r[0]))[0]
    return min(
        tied,
        key=lambda r: (
            0 if r[2] is not None else 1,
            -(r[2] if r[2] is not None else 0.0),
            -r[3],
            r[0],
        ),
    )[0]


def lane_check(lane):
    d = C.read(IN / f"{lane}.json")
    a = d["arms"]
    base = a["b161_V2"]
    out = {
        k: 0
        for k in (
            "I1",
            "I2",
            "I3",
            "I4",
            "I5",
            "I6",
            "rule_recomputed",
            "queries",
            "reused_gt0_after_q0",
            "arena_drop_ok",
            "replay_control",
            "replay_reuse",
            "replay_n",
        )
    }
    mat_b = {32: [], 128: []}
    reused_b = {32: [], 128: []}
    for i, b in enumerate(base):
        out["queries"] += 1
        same = lambda rec, keys: all(rec[k] == b[k] for k in keys)
        # I1: b163_V2 matches b161_V2 and b162_V2, no origin162/origin163 receipts
        v2_162 = a["b162_V2"][i]
        v2_163 = a["b163_V2"][i]
        if (
            same(v2_162, STATS + DECISION)
            and same(v2_163, STATS + DECISION)
            and v2_163["origin162"] is None
            and v2_163["origin163"] is None
        ):
            out["I1"] += 1
        # I2: Origin162 lazy preserved
        lz = a["b163_lazy162"][i]
        if (
            same(lz, STATS + DECISION)
            and lz["origin162"]["lazy_tt"]
            and lz["origin162"]["decision"] is None
            and lz["origin163"] is None
        ):
            out["I2"] += 1
        # I3: prefetch-kept lazy
        lp = a["b163_lazypref"][i]
        if (
            same(lp, STATS + DECISION)
            and lp["origin162"]["lazy_tt"]
            and lp["origin163"]["tt_lazy_prefetch"]
            and not lp["origin163"]["tt_reuse"]
        ):
            out["I3"] += 1
        # I4: bucket reuse across sequential queries
        ru = a["b163_reuse"][i]
        if (
            same(ru, STATS + DECISION)
            and ru["origin163"]["tt_reuse"]
            and ru["origin163"]["tt_lazy_prefetch"]
            and not ru["origin163"]["v4_bundle"]
            and ru["source_arena_alive_after_drop"] is False
        ):
            out["I4"] += 1
        if ru["source_arena_alive_after_drop"] is False:
            out["arena_drop_ok"] += 1
        if i > 0 and ru["origin163"]["tt_reused_buckets"] > 0:
            out["reused_gt0_after_q0"] += 1
        mat_b[b["budget"]].append(ru["origin162"]["tt_materialized_buckets"])
        reused_b[b["budget"]].append(ru["origin163"]["tt_reused_buckets"])
        # I5: V4 matches I1 stats and matches V2+hybrid chosen move
        hy = a["b163_hybrid"][i]
        v4 = a["b163_V4"][i]
        if (
            same(v4, STATS)
            and same(hy, STATS)
            and v4["chosen"] == hy["chosen"]
            and v4["origin162"]["decision"] == hy["origin162"]["decision"]
            and v4["origin163"]["v4_bundle"]
            and v4["origin163"]["tt_reuse"]
        ):
            out["I5"] += 1
        # I6: report-only QUARTZ162_TIE=last matches I1 chosen move and predicts prior & hybrid
        rl = a["b163_reuse_last"][i]
        rep = rl["origin162"]["decision"]
        pr = a["b163_prior"][i]
        if (
            same(rl, STATS + DECISION)
            and rep["rule"] == "last"
            and rep["native"] == b["chosen"]
            and pr["chosen"] == rep["prior"]
            and hy["chosen"] == rep["hybrid"]
        ):
            out["I6"] += 1
        if rep["overridden"] or (
            rule(b, "prior") == rep["prior"]
            and rule(b, "hybrid") == rep["hybrid"]
            and rule(b, "q") == rep["q"]
        ):
            out["rule_recomputed"] += 1
    for arm in ("b161_V2", "b163_reuse"):
        rp = d["replay"][arm]
        for c, f in zip(rp["cpu"], rp["fixed"]):
            key = "replay_control" if arm == "b161_V2" else "replay_reuse"
            out[key] += all(
                c[k] == f[k] for k in ("moves", "visits", "q", "chosen", "iterations")
            )
            if arm == "b163_reuse":
                out["replay_n"] += 1
    out["mat_mean"] = {str(n): float(np.mean(v)) for n, v in mat_b.items()}
    out["reused_mean_after_q0"] = {
        str(n): float(np.mean(v[1:])) for n, v in reused_b.items()
    }
    return out


def main():
    total, per = {}, {}
    for lane in E.lanes():
        per[lane] = lane_check(lane)
        for k, v in per[lane].items():
            if isinstance(v, int):
                total[k] = total.get(k, 0) + v
    q = total["queries"]
    problems = [
        k
        for k in (
            "I1",
            "I2",
            "I3",
            "I4",
            "I5",
            "I6",
            "rule_recomputed",
            "arena_drop_ok",
        )
        if total[k] != q
    ]
    if total["reused_gt0_after_q0"] != q - len(E.lanes()):
        problems.append("reused_gt0_after_q0")
    if total["replay_reuse"] != total["replay_n"]:
        problems.append("I7_replay_reuse")
    if total["replay_control"] != total["replay_n"]:
        problems.append("I7_replay_control")
    log = C.RUN / "logs" / "test163_targeted.log"
    text = log.read_text()
    results = [
        tuple(int(x) for x in m)
        for m in re.findall(
            r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", text
        )
    ]
    exit_ok = text.rstrip().endswith("EXIT 0")
    names = sorted(set(re.findall(r"^test (\S+) \.\.\. ok$", text, re.M)))
    new163 = [
        n
        for n in names
        if "163" in n
        or "tt_lazy_prefetch" in n
        or "tt_reuse_" in n
        or "tie162_v4_flags" in n
    ]
    tests = dict(
        results=results,
        exit_ok=exit_ok,
        passed=sum(r[0] for r in results),
        failed=sum(r[1] for r in results),
        new_tests_163=new163,
    )
    if not exit_ok or tests["failed"] != 0 or len(new163) < 4:
        problems.append("targeted_tests")
    build = C.read(C.RUN / "native163" / "BUILD163.json")
    buckets = {
        str(n): dict(
            mat_mean=float(np.mean([per[l]["mat_mean"][str(n)] for l in per])),
            reused_mean_after_q0=float(
                np.mean([per[l]["reused_mean_after_q0"][str(n)] for l in per])
            ),
        )
        for n in (32, 128)
    }
    final = dict(
        stage="C02",
        totals=total,
        buckets=buckets,
        tests=tests,
        build=dict(
            sha256=build["sha256"],
            bytes=build["bytes"],
            build_wall_seconds=build["build_wall_seconds"],
            build_cpu_seconds=build["build_cpu_seconds"],
            test_cpu_seconds=build["test_cpu_seconds"],
        ),
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C02_CHECK.json", final)
    print(
        "C02_CHECK",
        json.dumps(
            dict(
                passed=final["pass"],
                totals=total,
                buckets=buckets,
                tests=tests,
                sha=build["sha256"][:12],
                problems=problems,
            )
        ),
    )
    if not final["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
