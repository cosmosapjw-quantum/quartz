#!/usr/bin/env python3
"""Independent check of the C02 identity panels (R04 I1-I6) from the raw panel files.

Rules are recomputed here from the recorded root statistics (moves, visits, Q, prior) and compared with the native
decisions; nothing is read from the native report except to compare it."""

import json
import sys

import numpy as np

import common162 as C
import engine162 as E

IN = E.RUN / "identity162"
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


def engine_last(rec):
    """The engine's rule over materialized edges in descending-prior order (unstable order among equal priors)."""
    prior = {m: p for m, p in rec["prior"]}
    rows = [(m, v, prior.get(m, 0.0)) for m, v in zip(rec["moves"], rec["visits"])]
    top = max(r[1] for r in rows)
    return (
        [r for r in sorted(rows, key=lambda r: -r[2]) if r[1] == top][-1][0],
        top,
        sum(r[1] == top for r in rows),
    )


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
            "tied",
            "hybrid_changed",
            "prior_changed",
            "overridden",
            "replay_control",
            "replay_lazy",
            "replay_n",
        )
    }
    buckets = {32: [], 128: []}
    for i, b in enumerate(base):
        out["queries"] += 1
        same = lambda rec, keys: all(rec[k] == b[k] for k in keys)
        if (
            same(a["b162_V2"][i], STATS + DECISION)
            and a["b162_V2"][i]["origin162"] is None
        ):
            out["I2"] += 1
        lz = a["b162_lazy"][i]
        if (
            same(lz, STATS + DECISION)
            and lz["origin162"]["lazy_tt"]
            and lz["origin162"]["decision"] is None
        ):
            out["I1"] += 1
        buckets[b["budget"]].append(lz["origin162"]["tt_materialized_buckets"])
        last = a["b162_last"][i]
        rep = last["origin162"]["decision"]
        if (
            same(last, STATS + DECISION)
            and rep["rule"] == "last"
            and rep["native"] == b["chosen"]
        ):
            out["I3"] += 1
        if rep["overridden"]:
            out["overridden"] += 1
        ok4 = True
        for name in ("prior", "hybrid"):
            rec = a[f"b162_{name}"][i]
            want = b["chosen"] if rep["overridden"] else rule(b, name)
            ok4 &= same(rec, STATS) and rec["chosen"] == want
        out["I4"] += ok4
        v3 = a["b162_V3"][i]
        hy = a["b162_hybrid"][i]
        if (
            all(v3[k] == hy[k] for k in STATS + DECISION)
            and v3["origin162"]["decision"] == hy["origin162"]["decision"]
            and v3["origin162"]["v3_bundle"]
            and v3["origin162"]["lazy_tt"]
        ):
            out["I5"] += 1
        if (
            a["b162_prior"][i]["chosen"] == rep["prior"]
            and hy["chosen"] == rep["hybrid"]
        ):
            out["I6"] += 1
        eng, top, ntied = engine_last(b)
        if rep["overridden"] or (
            rule(b, "prior") == rep["prior"]
            and rule(b, "hybrid") == rep["hybrid"]
            and rule(b, "q") == rep["q"]
            and rep["top"] == top
            and rep["tied"] == ntied
        ):
            out["rule_recomputed"] += 1
        out["tied"] += ntied > 1
        out["hybrid_changed"] += hy["chosen"] != b["chosen"]
        out["prior_changed"] += a["b162_prior"][i]["chosen"] != b["chosen"]
    for arm in ("b161_V2", "b162_lazy"):
        rp = d["replay"][arm]
        for c, f in zip(rp["cpu"], rp["fixed"]):
            key = "replay_control" if arm == "b161_V2" else "replay_lazy"
            out[key] += all(
                c[k] == f[k] for k in ("moves", "visits", "q", "chosen", "iterations")
            )
            if arm == "b162_lazy":
                out["replay_n"] += 1
    out["buckets_mean"] = {n: float(np.mean(v)) for n, v in buckets.items()}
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
        for k in ("I1", "I2", "I3", "I4", "I5", "I6", "rule_recomputed")
        if total[k] != q
    ]
    if total["replay_lazy"] != total["replay_n"]:
        problems.append("replay_lazy")
    if total["replay_control"] != total["replay_n"]:
        problems.append("replay_control (replay identity does not hold for V2 itself)")
    m = lambda n: 256.0 * (1 - (1 - 1 / 256) ** n)
    buckets = {
        str(n): dict(
            mean=float(np.mean([per[l]["buckets_mean"][n] for l in per])),
            model_B_at_N_plus_1=m(n + 1),
        )
        for n in (32, 128)
    }
    value = dict(
        stage="C02",
        totals=total,
        buckets=buckets,
        per_lane=per,
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C02_PANEL_CHECK.json", value)
    print(
        "C02_PANEL", json.dumps(dict(totals=total, buckets=buckets, problems=problems))
    )
    log = C.RUN / "logs" / "test162_targeted.log"
    if log.exists():
        import re

        text = log.read_text()
        results = [
            tuple(int(x) for x in m)
            for m in re.findall(
                r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", text
            )
        ]
        exit_ok = text.rstrip().endswith("EXIT 0")
        names = sorted(set(re.findall(r"^test (\S+) \.\.\. ok$", text, re.M)))
        tests = dict(
            results=results,
            exit_ok=exit_ok,
            passed=sum(r[0] for r in results),
            failed=sum(r[1] for r in results),
            new_tests=[n for n in names if "tie162" in n or "lazy" in n],
        )
        build = C.read(C.RUN / "native162" / "BUILD162.json")
        ok = (
            value["pass"]
            and exit_ok
            and tests["failed"] == 0
            and len(tests["new_tests"]) >= 10
        )
        final = dict(
            stage="C02",
            panel=dict(totals=total, buckets=buckets, problems=problems),
            tests=tests,
            build=dict(sha256=build["sha256"], wall_seconds=build["wall_seconds"]),
            **{"pass": ok},
        )
        C.write(C.RUN / "pending_stage_drafts" / "C02_CHECK.json", final)
        print("C02_CHECK", json.dumps(dict(passed=ok, tests=tests)))


if __name__ == "__main__":
    main()
