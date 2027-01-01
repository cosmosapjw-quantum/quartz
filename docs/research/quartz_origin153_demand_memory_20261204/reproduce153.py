#!/usr/bin/env python3
"""Two declared timing replications; original153 observations remain immutable."""

import argparse, collections, math, statistics, time
from common153 import D, ROOT, RUN, read, write, sha, git
import research153 as R

PLAN = D / "REPRO_PLAN153.json"


def prepare():
    parent = R.guard()
    p = {
        "schema": "origin153_timing_replication_plan/v1",
        "source_commit": git("rev-parse", "HEAD"),
        "parent_plan_sha256": sha(R.PLAN),
        "parent_driver_sha256": sha(R.__file__),
        "replication_driver_sha256": sha(__file__),
        "binary_sha256": sha(R.BINARY),
        "panel_sha256": parent["panel_sha256"],
        "scoring_sha256": parent["scoring_sha256"],
        "motivation": "single-window macro L/F CPU effect is about3percent; assess sensitivity to execution timing before allocation credit",
        "replications": [1, 2],
        "canonical_cells_per_window": 1104,
        "workers": 1,
        "orders": {"1": "frozen canonical order", "2": "reverse canonical order"},
        "scope": "same frozen positions/models/seeds/caps; new process lifetimes and measured timings, not new independent game evidence",
        "allin_estimand": "native wait4 CPU plus Python client CPU for whole query lifecycle, including warmup, state operations, memory and process closure",
        "primary_aggregation": "equal weight to each of3windows; within each, mean log2 CPU ratio in each family; then equal mean over6families",
        "allocation_formula": "clip(-0.25*three_window_macro_mean_log2_cpu,-1,1); proposal priority only, not significance/probability",
        "original_results_sha256": sha(D / "RESULTS153.json"),
        "original_raw": {
            s["id"]: sha(RUN / "cost153" / f"{s['id']}.json") for s in R.cost_specs()
        },
    }
    if PLAN.exists():
        assert read(PLAN) == p
    else:
        write(PLAN, p)
    print("REPRO_PREPARED153", sha(PLAN), flush=True)


def guard():
    R.guard()
    p = read(PLAN)
    assert p["parent_plan_sha256"] == sha(R.PLAN)
    assert p["parent_driver_sha256"] == sha(R.__file__)
    assert p["replication_driver_sha256"] == sha(__file__)
    assert p["binary_sha256"] == sha(R.BINARY)
    for ident, digest in p["original_raw"].items():
        assert sha(RUN / "cost153" / f"{ident}.json") == digest
    return p


def run(rep):
    p = guard()
    assert rep in p["replications"]
    specs = R.cost_specs()
    if rep == 2:
        specs = list(reversed(specs))
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    for i, s in enumerate(specs):
        cell = {
            **s,
            "id": f"rep{rep}--{s['id']}",
            "canonical_id": s["id"],
            "measurement_replication": rep,
            "replication_plan_sha256": sha(PLAN),
        }
        R.cost_one(cell)
        if (i + 1) % 100 == 0:
            print("REPRO_PROGRESS153", rep, i + 1, flush=True)
    out = {
        "replication": rep,
        "completed": len(specs),
        "replication_plan_sha256": sha(PLAN),
        "client_cpu_ns": time.process_time_ns() - c0,
        "wall_ns": time.perf_counter_ns() - w0,
        "scope": "supervisor total; paired native+client lifecycle CPU is in each cell",
    }
    write(D / f"REPRO_RUN{rep}_153.json", out)
    print("REPRO_DONE153", rep, len(specs), flush=True)


def analyze():
    guard()
    windows = []
    allpairs = []
    allraw = {}
    repeat_trace_differences = collections.Counter()
    original_queries = {}
    for rep in (0, 1, 2):
        idx = {}
        for s in R.cost_specs():
            ident = s["id"] if rep == 0 else f"rep{rep}--{s['id']}"
            path = RUN / "cost153" / f"{ident}.json"
            x = read(path)
            assert x["status"] == "completed" and x["native_process"]["exit_code"] == 0
            assert x["plan_sha256"] == sha(R.PLAN) and x["binary_sha256"] == sha(
                R.BINARY
            )
            assert x["cell"]["id"] == ident
            if rep:
                assert x["cell"]["replication_plan_sha256"] == sha(PLAN)
            for q in x["queries"]:
                assert (
                    q["physical_budget_used"]
                    == q["evaluator_calls"]
                    == q["root_evaluator_calls"] + q["iteration_evaluator_calls"]
                )
                assert q["root_visits"] == q["iterations"] == q["work_tokens_used"]
                assert (
                    q["memory"]["stale_evaluator_hits"]
                    == q["memory"]["historical_visits_imported"]
                    == 0
                )
                assert q["evaluator_calls"] <= s["cap"] + (s["arm"] in ("F", "L"))
            idx[s["lane"], s["context"], s["cap"], s["arm"]] = x
            allraw[ident] = sha(path)
            traces = [(q["policy"], q["chosen"], q["root_value"]) for q in x["queries"]]
            if not rep:
                original_queries[s["id"]] = traces
            elif traces != original_queries[s["id"]]:
                repeat_trace_differences[f"rep{rep}:{s['arm']}"] += 1
        pairs = []
        for lane in R.lanes():
            for ctx in (
                "repeat_root",
                "forward_descendant",
                "trained_epoch",
                "repeat8",
            ):
                for cap in (16, 32, 64):
                    for base, alt in (("F", "L"), ("P", "R")):
                        b = idx[lane, ctx, cap, base]
                        a = idx[lane, ctx, cap, alt]
                        if base == "F":
                            assert len(a["queries"]) == len(b["queries"])
                            for qa, qb in zip(a["queries"], b["queries"]):
                                assert (
                                    qa["policy"],
                                    qa["chosen"],
                                    qa["root_value"],
                                ) == (qb["policy"], qb["chosen"], qb["root_value"])
                        pairs.append(
                            {
                                "replication": rep,
                                "lane": lane,
                                "family": R.family(lane),
                                "context": ctx,
                                "cap": cap,
                                "comparison": alt + "/" + base,
                                "cpu_ratio": a["allin_cpu_ns"] / b["allin_cpu_ns"],
                                "wall_ratio": a["allin_wall_ns"] / b["allin_wall_ns"],
                                "physical_ratio": a["physical_calls"]
                                / max(1, b["physical_calls"]),
                                "logical_ratio": a["logical_iterations"]
                                / max(1, b["logical_iterations"]),
                                "base_id": b["cell"]["id"],
                                "candidate_id": a["cell"]["id"],
                            }
                        )
        summary = {}
        for comp in ("L/F", "R/P"):
            groups = collections.defaultdict(list)
            for x in pairs:
                if x["comparison"] == comp:
                    groups[x["family"]].append(math.log2(x["cpu_ratio"]))
            families = {f: statistics.mean(v) for f, v in groups.items()}
            assert len(families) == 6
            contexts = {
                ctx: {
                    k: statistics.median(
                        x[k]
                        for x in pairs
                        if x["comparison"] == comp and x["context"] == ctx
                    )
                    for k in (
                        "cpu_ratio",
                        "wall_ratio",
                        "physical_ratio",
                        "logical_ratio",
                    )
                }
                for ctx in (
                    "repeat_root",
                    "forward_descendant",
                    "trained_epoch",
                    "repeat8",
                )
            }
            summary[comp] = {
                "family_mean_log2_cpu": families,
                "macro_mean_log2_cpu": statistics.mean(families.values()),
                "contexts": contexts,
            }
        windows.append({"replication": rep, "cells": len(idx), "summary": summary})
        allpairs.extend(pairs)
    pooled = {}
    for comp in ("L/F", "R/P"):
        m = statistics.mean(w["summary"][comp]["macro_mean_log2_cpu"] for w in windows)
        pooled[comp] = {
            "macro_mean_log2_cpu": m,
            "geometric_cpu_ratio": 2**m,
            "allocation_cost_score": max(-1.0, min(1.0, -0.25 * m)),
            "window_macro_log2_cpu": [
                w["summary"][comp]["macro_mean_log2_cpu"] for w in windows
            ],
            "families": {
                f: statistics.mean(
                    w["summary"][comp]["family_mean_log2_cpu"][f] for w in windows
                )
                for f in windows[0]["summary"][comp]["family_mean_log2_cpu"]
            },
        }
    result = {
        "schema": "origin153_timing_replication_results/v1",
        "status": "completed",
        "replication_plan_sha256": sha(PLAN),
        "parent_plan_sha256": sha(R.PLAN),
        "binary_sha256": sha(R.BINARY),
        "raw_cells": len(allraw),
        "fixed_logical_equal_pairs": 828,
        "paired_comparisons": len(allpairs),
        "windows": windows,
        "pooled": pooled,
        "across_window_trace_difference_cells": dict(repeat_trace_differences),
        "raw_id_sha_map": allraw,
        "scope": "three measured serial windows on the same frozen positions/models; correlated pilot observations, no confidence interval or new strength trials",
    }
    write(D / "REPRO_PAIRS153.json", allpairs)
    write(D / "REPRO_RESULTS153.json", result)
    print("REPRO_RESULT153", pooled, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "run", "analyze"))
    p.add_argument("--rep", type=int)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "run":
        run(a.rep)
    else:
        analyze()
