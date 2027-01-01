#!/usr/bin/env python3
"""Read-only reconciliation of frozen154 costs, actual fits and native games."""

import argparse, collections, hashlib, json, math, statistics
from common154 import D, RUN, read, write, sha
import research154 as R


def macro(rows, key):
    lane_groups = collections.defaultdict(list)
    for row in rows:
        lane_groups[row["lane"]].append(row[key])
    lanes = {k: statistics.mean(v) for k, v in lane_groups.items()}
    families = {
        f: statistics.mean(v for lane, v in lanes.items() if R.family(lane) == f)
        for f in R.FAMILIES
    }
    return {
        "lanes": lanes,
        "families": families,
        "macro": statistics.mean(families.values()),
    }


def bounds(rows):
    n = len(rows)
    w = sum(x.get("candidate_outcome") == 1 for x in rows)
    d = sum(x.get("candidate_outcome") == 0 for x in rows)
    l = sum(x.get("candidate_outcome") == -1 for x in rows)
    u = n - w - d - l
    return {
        "N": n,
        "W": w,
        "D": d,
        "L": l,
        "unknown": u,
        "completion_interval": [(w - l - u) / n, (w - l + u) / n] if n else [-1.0, 1.0],
    }


def game_summary(rows):
    eligible = [x for x in rows if x["strength_credit_eligible"]]
    families = {
        f: bounds([x for x in eligible if R.family(x["spec"]["lane"]) == f])
        for f in R.FAMILIES
    }
    return {
        "all": bounds(rows),
        "eligible": bounds(eligible),
        "alias_null_controls": len(rows) - len(eligible),
        "families": families,
        "macro_completion_interval": [
            statistics.mean(x["completion_interval"][i] for x in families.values())
            for i in (0, 1)
        ],
        "status_counts": dict(collections.Counter(x["status"] for x in rows)),
        "overlap_games": sum(bool(x["overlap_encounters"]) for x in rows),
    }


def analyze(windows=2):
    plan = R.guard()
    assert windows in (1, 2)
    raw = []
    raw_sha = {}
    index = {}
    for window in range(windows):
        for spec in R.cost_specs(window):
            p = RUN / "cost154" / f"{spec['id']}.json"
            x = read(p)
            assert (
                x["cell"] == spec
                and x["plan_sha256"] == sha(R.PLAN)
                and x["binary_sha256"] == sha(R.BINARY)
            )
            assert x["status"] == "completed" and x["native_process"]["exit_code"] == 0
            assert (
                x["allin_cpu_ns"] == x["native_process"]["cpu_ns"] + x["client_cpu_ns"]
                and x["allin_cpu_ns"] > 0
            )
            assert x["physical_calls"] == sum(
                q["evaluator_calls"] for q in x["queries"]
            )
            assert x["logical_iterations"] == sum(q["iterations"] for q in x["queries"])
            assert len(x["queries"]) == (8 if spec["context"] == "repeat8" else 2)
            for q in x["queries"]:
                assert (
                    q["physical_budget_used"] == q["evaluator_calls"]
                    and q["root_visits"] == q["iterations"]
                )
                assert (
                    q["memory"]["stale_evaluator_hits"]
                    == q["memory"]["historical_visits_imported"]
                    == 0
                )
                if spec["arm"] in ("G", "Z"):
                    g = q["gate_decision"]
                    assert g and g["gate_sha256"] == plan["gate_sha256"]
                    if spec["arm"] == "Z":
                        assert g["memory_admit"] is False
                else:
                    assert q["gate_decision"] is None
            raw.append(x)
            raw_sha[spec["id"]] = sha(p)
            key = tuple(
                spec[k] for k in ("window", "lane", "context", "cap", "resource", "arm")
            )
            index[key] = x
    pairs = []
    equal_pairs = 0
    for w in range(windows):
        for lane in R.lanes():
            for ctx in (
                "repeat_root",
                "forward_descendant",
                "trained_epoch",
                "repeat8",
            ):
                for cap in (16, 32):
                    for resource in ("fixed_logical", "cpu"):
                        for a, b in (("M", "F"), ("G", "F"), ("Z", "F"), ("G", "M")):
                            alt = index[w, lane, ctx, cap, resource, a]
                            base = index[w, lane, ctx, cap, resource, b]
                            assert len(alt["queries"]) == len(base["queries"])
                            if resource == "fixed_logical":
                                for qa, qb in zip(alt["queries"], base["queries"]):
                                    assert (
                                        qa["policy"] == qb["policy"]
                                        and qa["chosen"] == qb["chosen"]
                                        and qa["root_value"] == qb["root_value"]
                                    )
                                equal_pairs += 1
                            ratio = alt["allin_cpu_ns"] / base["allin_cpu_ns"]
                            identity = {
                                "base": raw_sha[base["cell"]["id"]],
                                "candidate": raw_sha[alt["cell"]["id"]],
                            }
                            pair = {
                                "id": f"w{w}|{lane}|{ctx}|{cap}|{resource}|{a}/{b}",
                                "window": w,
                                "lane": lane,
                                "family": R.family(lane),
                                "context": ctx,
                                "cap": cap,
                                "resource": resource,
                                "comparison": a + "/" + b,
                                "base_id": base["cell"]["id"],
                                "candidate_id": alt["cell"]["id"],
                                "raw_sha256": identity,
                                "pair_sha256": hashlib.sha256(
                                    json.dumps(identity, sort_keys=True).encode()
                                ).hexdigest(),
                                "cpu_ratio": ratio,
                                "log2_cpu_ratio": math.log2(ratio),
                                "wall_ratio": alt["allin_wall_ns"]
                                / base["allin_wall_ns"],
                                "cpu_saving_ns_per_query": (
                                    base["allin_cpu_ns"] - alt["allin_cpu_ns"]
                                )
                                / len(alt["queries"]),
                                "physical_ratio": alt["physical_calls"]
                                / max(1, base["physical_calls"]),
                                "logical_ratio": alt["logical_iterations"]
                                / max(1, base["logical_iterations"]),
                                "chosen_disagreements": sum(
                                    qa["chosen"] != qb["chosen"]
                                    for qa, qb in zip(alt["queries"], base["queries"])
                                ),
                            }
                            pairs.append(pair)
    cost = {}
    for resource in ("fixed_logical", "cpu"):
        cost[resource] = {}
        for comp in ("M/F", "G/F", "Z/F", "G/M"):
            rows = [
                p
                for p in pairs
                if p["resource"] == resource and p["comparison"] == comp
            ]
            agg = macro(rows, "log2_cpu_ratio")
            agg["macro_cpu_geomean_ratio"] = 2 ** agg["macro"]
            agg["family_cpu_geomean_ratio"] = {
                f: 2**v for f, v in agg["families"].items()
            }
            agg["contexts"] = {
                ctx: {
                    "cpu_geomean_ratio": 2
                    ** macro(
                        [r for r in rows if r["context"] == ctx], "log2_cpu_ratio"
                    )["macro"],
                    "median_physical_ratio": statistics.median(
                        r["physical_ratio"] for r in rows if r["context"] == ctx
                    ),
                    "median_logical_ratio": statistics.median(
                        r["logical_ratio"] for r in rows if r["context"] == ctx
                    ),
                }
                for ctx in (
                    "repeat_root",
                    "forward_descendant",
                    "trained_epoch",
                    "repeat8",
                )
            }
            agg["windows"] = {
                str(w): 2
                ** macro([r for r in rows if r["window"] == w], "log2_cpu_ratio")[
                    "macro"
                ]
                for w in range(windows)
            }
            agg["additive_saving_ns_per_query"] = macro(rows, "cpu_saving_ns_per_query")
            cost[resource][comp] = agg
    fits = {}
    fit_paths = {}
    for lane in R.lanes():
        for sd in R.SEEDS:
            for label in R.LABELS:
                path = R.model(lane, sd, label).with_suffix(".fit.json")
                x = read(path)
                assert (
                    x["plan_sha256"] == sha(R.PLAN)
                    and x["status"] == "completed"
                    and x["updates"] == 48
                )
                assert (
                    x["final_sha256"] == sha(R.model(lane, sd, label))
                    and x["changed_parameters"] > 0
                )
                assert x["teacher_sha256"] == sha(R.OUT / "teachers" / f"{lane}.json")
                assert (
                    x["backward_passes"] == x["optimizer_updates"] == 48
                    and len(x["step_receipts"]) == 48
                )
                assert all(math.isfinite(t["gradient_l2"]) for t in x["step_receipts"])
                fits[lane, sd, label] = x
                fit_paths[lane, sd, label] = path
    learning = []
    for lane in R.lanes():
        for sd in R.SEEDS:
            for a, b in (("M", "F"), ("G", "F"), ("D", "G")):
                aa, bb = fits[lane, sd, a], fits[lane, sd, b]
                ar, br = (
                    aa["heldout_reference"]["test"],
                    bb["heldout_reference"]["test"],
                )
                learning.append(
                    {
                        "id": f"{lane}|{sd}|{a}/{b}",
                        "lane": lane,
                        "family": R.family(lane),
                        "seed": sd,
                        "comparison": a + "/" + b,
                        "alias": aa["final_sha256"] == bb["final_sha256"],
                        "base_CE_MSE_improvement": br["loss"] - ar["loss"],
                        "hinge_improvement": br["hinge_excess"] - ar["hinge_excess"],
                        "proxy_regret_improvement": br[
                            "raw_class_worst_member_proxy_regret"
                        ]
                        - ar["raw_class_worst_member_proxy_regret"],
                        "candidate_reference_coverage": ar[
                            "reference_visited_fraction"
                        ],
                        "candidate_alias_floor": ar["alias_floor"],
                        "raw_sha256": {
                            "candidate": sha(fit_paths[lane, sd, a]),
                            "baseline": sha(fit_paths[lane, sd, b]),
                        },
                    }
                )
    learning_summary = {}
    for comp in ("M/F", "G/F", "D/G"):
        rows = [x for x in learning if x["comparison"] == comp]
        learning_summary[comp] = {
            k: macro(rows, k)
            for k in (
                "base_CE_MSE_improvement",
                "hinge_improvement",
                "proxy_regret_improvement",
            )
        }
        learning_summary[comp]["aliases"] = sum(x["alias"] for x in rows)
    games = []
    game_sha = {}
    for spec in R.game_specs():
        path = R.OUT / "games" / f"{spec['id']}.json"
        g = read(path)
        assert (
            g["spec"] == spec
            and g["plan_sha256"] == sha(R.PLAN)
            and g["status"] != "running"
        )
        if g["candidate_outcome"] is not None:
            assert (
                g["status"] == "completed"
                and g["native_process"]["exit_code"] == 0
                and g["last_state"]["terminal"]
            )
            expected = g["last_state"]["outcome_first"] * spec["candidate_player"]
            assert g["candidate_outcome"] == expected
        games.append(g)
        game_sha[spec["id"]] = sha(path)
    gameout = {}
    for kind, comparisons in (
        ("search", ("M/F", "G/F")),
        ("weight", ("M/F", "G/F", "D/G")),
    ):
        gameout[kind] = {
            comp: game_summary(
                [
                    g
                    for g in games
                    if g["spec"]["kind"] == kind and g["spec"]["comparison"] == comp
                ]
            )
            for comp in comparisons
        }
    q = [q for cell in raw for q in cell["queries"]]
    diagnostics = {
        "queries": len(q),
        "memory_admit_fraction": {
            a: statistics.mean(
                bool(q.get("memory_admit", a == "M"))
                for cell in raw
                if cell["cell"]["arm"] == a
                for q in cell["queries"]
            )
            for a in R.ARMS
        },
        "root_minimum_count": sum(
            x["stop_reason"] == "cpu_budget_root_minimum" for x in q
        ),
        "stop_reasons": dict(collections.Counter(x["stop_reason"] for x in q)),
        "cpu_threshold_overrun_ns_max": max(x["cpu_threshold_overrun_ns"] for x in q),
        "post_stop_cpu_ns_total": sum(x["post_stop_cpu_ns"] for x in q),
        "gate_inference_cpu_ns_total": sum(
            x["gate_decision"]["client_cpu_ns"] for x in q if x["gate_decision"]
        ),
    }
    memory_keys = sorted(
        {k for x in q for k, v in x["memory"].items() if type(v) in (int, float)}
    )
    diagnostics["memory_metric_sums"] = {
        k: sum(x["memory"].get(k, 0) for x in q) for k in memory_keys
    }
    diagnostics["memory_observation_statistics"] = {
        k: {
            "maximum": max(x["memory"].get(k, 0) for x in q),
            "mean": statistics.mean(x["memory"].get(k, 0) for x in q),
            "observations": len(q),
        }
        for k in memory_keys
    }
    diagnostics["memory_aggregation_scope"] = (
        "Per-query receipt observations. Gauge sums (RSS, capacities, retained bytes/records) are not unique allocation or peak memory; cumulative counters may repeat across queries. Use per-observation maximum/mean with the native field definition; timing diagnostics remain nested and are never added to primary all-in CPU."
    )
    result = {
        "analyzer_sha256": sha(__file__),
        "schema": "origin154_reconciled_results/v1",
        "plan_sha256": sha(R.PLAN),
        "binary_sha256": sha(R.BINARY),
        "panel_sha256": sha(R.OUT / "PANEL154.json"),
        "gate_sha256": plan["gate_sha256"],
        "windows": windows,
        "cost_cells": len(raw),
        "paired_contrasts": len(pairs),
        "fixed_logical_equal_contrasts": equal_pairs,
        "cost": cost,
        "training": {
            "fits": len(fits),
            "updates_per_fit": 48,
            "total_optimizer_updates": 48 * len(fits),
            "comparisons": learning_summary,
        },
        "native_games": gameout,
        "native_game_total": len(games),
        "diagnostics": diagnostics,
        "interpretation": "finite descriptive pilot; repeated windows, shared baselines, openings and family/lane models induce dependence; no Elo or confidence interval claim",
        "raw_cost_sha256": raw_sha,
        "raw_game_sha256": game_sha,
    }
    suffix = "WINDOW0" if windows == 1 else "ALL"
    write(D / f"COST_PAIRS154_{suffix}.json", pairs)
    write(D / f"LEARNING_PAIRS154_{suffix}.json", learning)
    write(D / f"RESULTS154_{suffix}.json", result)
    if windows == 2:
        write(D / "RESULTS154.json", result)
    print(
        json.dumps(
            {
                "windows": windows,
                "cost_cells": len(raw),
                "fits": len(fits),
                "native_games": len(games),
                "cpu_ratios": {
                    r: {c: v["macro_cpu_geomean_ratio"] for c, v in cs.items()}
                    for r, cs in cost.items()
                },
                "learning_base_loss": {
                    c: v["base_CE_MSE_improvement"]["macro"]
                    for c, v in learning_summary.items()
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--windows", type=int, default=2)
    a = p.parse_args()
    analyze(a.windows)
