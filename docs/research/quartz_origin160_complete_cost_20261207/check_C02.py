#!/usr/bin/env python3
"""C02: Origin160 native switches — unit tests, identity panel summary, switch probes.

Reads RUN/identity160/<lane>.json (identity160.py), the cargo test log, and runs two small
probes: prior temperature (tau = 1 identity, tau = 2 effect) and the root-minimum contract at a
CPU budget below the entry cost. Writes RUN/identity160/IDENTITY160.json and C02_CHECK.json.
"""

import gzip
import json
import re
import subprocess

import numpy as np

import common160 as C
import engine160 as E

RUN = C.RUN
OUT = RUN / "identity160"
KEYS = ("chosen", "visits", "q", "root_value", "iterations", "evaluator_calls")
PROBE_LANES = ("tictactoe", "gomoku9", "go9_cn")


def identity_summary():
    arms, lanes = {}, {}
    for lane in E.lanes():
        d = C.read(OUT / f"{lane}.json")
        base = d["arms"]["b159"]
        lanes[lane] = {}
        for arm, records in d["arms"].items():
            equal = sum(
                all(a[k] == b[k] for k in KEYS)
                and a["root"] == b["root"]
                and a["budget"] == b["budget"]
                and a["model"] == b["model"]
                for a, b in zip(base, records)
            )
            s = arms.setdefault(arm, dict(queries=0, equal=0, cpu_ns=0, clock_reads=[]))
            s["queries"] += len(records)
            s["equal"] += equal
            s["cpu_ns"] += sum(r["cpu_ns"] for r in records)
            s["clock_reads"].extend(
                r["clock_reads"] for r in records if r["clock_reads"] is not None
            )
            lanes[lane][arm] = dict(
                queries=len(records),
                equal=equal,
                cpu_ns=sum(r["cpu_ns"] for r in records),
            )
    for s in arms.values():
        reads = s.pop("clock_reads")
        s["clock_reads"] = dict(min=min(reads), max=max(reads)) if reads else None
        s["cpu_ratio_vs_b159"] = s["cpu_ns"] / arms["b159"]["cpu_ns"]
    return arms, lanes


def roots(lane, count=16):
    with gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt") as stream:
        return json.load(stream)[:count]


def probe(env, budget=None, iterations=32):
    E.bind_binary(E.BINARY160, None, kernel="transposed", extra_env=env)
    out = []
    for lane in PROBE_LANES:
        native = E.Native(OUT / "logs" / f"probe_{lane}.jsonl")
        try:
            for row in roots(lane):
                native.open(lane, row["history"], features=False)
                sd = E.seed("probe160", lane, row["id"])
                model = str(E.frozen_model(lane))
                r = (
                    native.fixed(model, iterations, sd, scores=True)
                    if budget is None
                    else native.cpu(model, budget, sd, scores=True)
                )
                out.append(
                    dict(
                        lane=lane,
                        root=row["id"],
                        visits=[s["visits"] for s in r["root_action_scores"]],
                        iterations=r["iterations"],
                        stop=r["stop_reason"],
                        origin160=r["memory"].get("origin160"),
                        init=r["initialization_cpu_ns"],
                        used=r["cpu_used_at_stop_ns"],
                        first=r.get("first_simulation_cpu_ns"),
                        overrun=r["cpu_threshold_overrun_ns"],
                    )
                )
                native.forget()
        finally:
            native.close()
    return out


def main():
    E.protocol_log("lifetime")
    checks = {}
    log = (RUN / "logs/libtest160.log").read_text()
    m = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed", log)
    names = re.findall(r"test (\S*memory160\S*) \.\.\. ok", log)
    checks["native_unit_tests"] = dict(
        results=[tuple(map(int, x)) for x in m],
        memory160_tests_ok=sorted(names),
        ok=bool(m) and all(int(f) == 0 for _, f in m) and len(names) == 3,
    )
    arms, lanes = identity_summary()
    checks["identity_panel"] = {
        arm: dict(queries=s["queries"], equal=s["equal"]) for arm, s in arms.items()
    }
    checks["identity_all_equal"] = all(
        s["equal"] == s["queries"] == arms["b159"]["queries"] for s in arms.values()
    )
    checks["deadline_clock_reads"] = {
        a: arms[a]["clock_reads"] for a in ("b160_POLL", "b160_V")
    }
    base = probe({})
    tau1 = probe({"QUARTZ160_PRIOR_TEMPERATURE": "1.0"})
    tau2 = probe({"QUARTZ160_PRIOR_TEMPERATURE": "2.0"})
    checks["temperature_tau1_identity"] = all(
        a["visits"] == b["visits"] for a, b in zip(base, tau1)
    )
    changed = sum(a["visits"] != b["visits"] for a, b in zip(base, tau2))
    checks["temperature_tau2"] = dict(
        roots=len(base),
        visit_vectors_changed=changed,
        receipt=tau2[0]["origin160"]["prior_temperature"],
    )
    rmin = probe({"QUARTZ160_ROOT_MINIMUM": "1", "QUARTZ160_V": "1"}, budget=1000)
    plain = probe({"QUARTZ160_V": "1"}, budget=1000)
    checks["root_minimum"] = dict(
        queries=len(rmin),
        min_iterations=min(r["iterations"] for r in rmin),
        stops=sorted({r["stop"] for r in rmin}),
        first_simulation_recorded=all(r["first"] is not None for r in rmin),
        inherited_contract_init_only=sum(r["iterations"] == 0 for r in plain),
        median_overrun_over_first=float(
            np.median([r["overrun"] / max(1, r["first"]) for r in rmin])
        ),
    )
    diff = subprocess.check_output(
        ["git", "diff", "--stat", C.PARENT, "--", *C.SOURCE_PATHS],
        cwd=C.ROOT,
        text=True,
    )
    checks["source_diff_stat"] = (
        diff.strip().splitlines()[-1] if diff.strip() else "none"
    )
    summary = dict(
        schema="origin160_identity_summary/v1",
        binary160=dict(path=str(E.BINARY160), sha256=E.sha(E.BINARY160)),
        binary159=dict(path=str(E.BINARY159), sha256=E.BINARY159_SHA),
        arms=arms,
        lanes=lanes,
        note="cpu_ns totals are a single concurrent run under load; timing claims come from C05",
    )
    E.write(OUT / "IDENTITY160.json", summary)
    passed = (
        checks["native_unit_tests"]["ok"]
        and checks["identity_all_equal"]
        and checks["temperature_tau1_identity"]
        and changed > 0
        and checks["root_minimum"]["min_iterations"] >= 1
        and checks["root_minimum"]["stops"] == ["cpu_budget_exhausted"]
        and checks["deadline_clock_reads"]["b160_V"]["max"] == 2
    )
    value = dict(
        stage="C02",
        checks=checks,
        identity_summary_sha256=E.sha(OUT / "IDENTITY160.json"),
        binary=dict(path=str(E.BINARY160), sha256=E.sha(E.BINARY160)),
    )
    value["pass"] = bool(passed)
    C.write(RUN / "pending_stage_drafts/C02_CHECK.json", value)
    print("C02_CHECK", json.dumps(value, default=str)[:3000], flush=True)


if __name__ == "__main__":
    main()
