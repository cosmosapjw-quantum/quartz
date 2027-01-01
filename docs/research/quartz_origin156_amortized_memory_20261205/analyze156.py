#!/usr/bin/env python3
"""Reconcile Origin156's complete sessions, fits and games; no experiments run here.

Pure aggregation/validation helpers are importable without a live repository.
Raw inputs are never edited. Output evidence is descriptive and source-bound.
"""

import argparse, collections, hashlib, json, math, statistics
from pathlib import Path
import numpy as np
import reconcile_fit156 as RF

FAMILIES = ("tictactoe", "chess", "go", "gomoku", "connect4", "hex")
MAIN_COMPARISONS = (
    ("M", "F"),
    ("G", "F"),
    ("G", "M"),
    ("T", "G"),
    ("T", "B"),
    ("B", "G"),
)
BINDING_COMPARISONS = (
    ("gate", "legacy155"),
    ("model", "legacy155"),
    ("model_gate", "legacy155"),
    ("model_gate", "gate"),
    ("model_gate", "model"),
)
LEARNING_COMPARISONS = (
    ("M", "F"),
    ("G", "F"),
    ("T", "G"),
    ("T", "B"),
    ("D", "G"),
    ("P", "G"),
    ("P", "D"),
    ("Q", "P"),
    ("Q", "G"),
)


def family(lane):
    if lane.startswith("chess"):
        return "chess"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "gomoku"
    if lane.startswith("go"):
        return "go"
    return {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[
        lane
    ]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def identity(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def save(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(p)


def macro(rows, key, expected_families=FAMILIES, expected_lanes=None):
    grouped = collections.defaultdict(list)
    for row in rows:
        v = row[key]
        need(
            type(v) in (int, float) and math.isfinite(v), "nonfinite macro input " + key
        )
        need(
            row.get("family", family(row["lane"])) == family(row["lane"]),
            "family mismatch",
        )
        grouped[row["lane"]].append(v)
    need(grouped, "empty macro rows")
    if expected_lanes is not None:
        need(
            set(grouped) == set(expected_lanes), "missing lane must not change estimand"
        )
    lanes = {k: statistics.mean(v) for k, v in grouped.items()}
    present = {family(k) for k in lanes}
    need(present == set(expected_families), "missing family must not change estimand")
    families = {
        f: statistics.mean(v for k, v in lanes.items() if family(k) == f)
        for f in expected_families
    }
    return {
        "lanes": lanes,
        "families": families,
        "macro": statistics.mean(families.values()),
        "scope": "within-lane mean, then equal lane weights within each of the declared families, then equal family weights",
    }


def bounds(rows, value_key="candidate_outcome"):
    n = len(rows)
    values = [x.get(value_key) for x in rows]
    need(
        all(v is None or type(v) in (int, float) and v in (-1, 0, 1) for v in values),
        "invalid outcome",
    )
    w = sum(v == 1 for v in values)
    d = sum(v == 0 for v in values)
    l = sum(v == -1 for v in values)
    u = n - w - d - l
    return {
        "N": n,
        "W": w,
        "D": d,
        "L": l,
        "unknown": u,
        "completion_interval": [(w - l - u) / n, (w - l + u) / n] if n else [-1.0, 1.0],
        "interval_kind": "deterministic unknown-outcome completion bounds; not a confidence interval",
        "empty_coverage": n == 0,
    }


def game_summary(rows, expected_lanes):
    eligible = [x for x in rows if x["strength_credit_eligible"]]
    lane_bounds = {
        lane: bounds([x for x in eligible if x["spec"]["lane"] == lane])
        for lane in expected_lanes
    }
    families = {
        f: bounds([x for x in eligible if family(x["spec"]["lane"]) == f])
        for f in FAMILIES
    }
    macro_family = {
        f: [
            statistics.mean(
                lane_bounds[lane]["completion_interval"][i]
                for lane in expected_lanes
                if family(lane) == f
            )
            for i in (0, 1)
        ]
        for f in FAMILIES
    }
    missing = [lane for lane, b in lane_bounds.items() if b["empty_coverage"]]
    return {
        "all": bounds(rows),
        "eligible": bounds(eligible),
        "alias_null_controls": len(rows) - len(eligible),
        "lanes": lane_bounds,
        "families": families,
        "family_macro_completion_intervals": macro_family,
        "macro_completion_interval": [
            statistics.mean(v[i] for v in macro_family.values()) for i in (0, 1)
        ],
        "missing_eligible_lanes": missing,
        "missing_eligible_families": [
            f for f, b in families.items() if b["empty_coverage"]
        ],
        "status_counts": dict(collections.Counter(x["status"] for x in rows)),
        "overlap_games": sum(bool(x.get("overlap_encounters")) for x in rows),
        "opening_counts": dict(
            collections.Counter(str(x["spec"]["opening_index"]) for x in rows)
        ),
        "raw_ids": [x["spec"]["id"] for x in rows],
        "eligible_raw_ids": [x["spec"]["id"] for x in eligible],
        "interval_scope": "equal-family, within-family equal-lane completion bounds; aliases excluded from strength and empty coverage retained explicitly",
    }


def validate_cost_record(x, spec, plan_sha, binary_sha, gate_hashes):
    need(
        x["schema"] == "origin156_cost/v1" and x["cell"] == spec,
        "cost schema/spec mismatch",
    )
    need(
        x["plan_sha256"] == plan_sha and x["binary_sha256"] == binary_sha,
        "cost source identity mismatch",
    )
    need(
        x["status"] == "completed"
        and x["failure"] is None
        and x["native_process"]["exit_code"] == 0,
        "cost failed/incomplete; retain raw",
    )
    need(
        type(x["allin_cpu_ns"]) is int and x["allin_cpu_ns"] > 0, "invalid complete CPU"
    )
    need(
        all(
            type(v) is int and v >= 0
            for v in (x["native_process"]["cpu_ns"], x["client_cpu_ns"])
        ),
        "invalid complete CPU component",
    )
    need(
        x["allin_cpu_ns"] == x["native_process"]["cpu_ns"] + x["client_cpu_ns"],
        "nested/double-counted complete CPU",
    )
    need(
        x["allin_wall_ns"] > 0 and len(x["queries"]) == spec["queries"],
        "incomplete episode",
    )
    need(
        x["physical_calls"] == sum(q["evaluator_calls"] for q in x["queries"]),
        "physical count mismatch",
    )
    need(
        x["logical_iterations"] == sum(q["iterations"] for q in x["queries"]),
        "logical count mismatch",
    )
    previous_binding = None
    previous_trace = [0.0, 0.0]
    previous_tick = 0
    for qi, q in enumerate(x["queries"]):
        need(
            q["resource_mode"] == spec["resource"] and q["nominal_cap"] == spec["cap"],
            "query resource mismatch",
        )
        need(
            q["physical_budget_used"]
            == q["evaluator_calls"]
            == q["root_evaluator_calls"] + q["iteration_evaluator_calls"],
            "query physical accounting",
        )
        need(
            q["root_visits"] == q["iterations"]
            and 0 <= q["iterations"] <= q["logical_limit"],
            "query visits",
        )
        for k in (
            "initial_live_visits",
            "initial_live_w",
            "initial_live_m2",
            "historical_visits_imported",
            "stale_evaluator_hits",
        ):
            need(q["memory"][k] == 0, "stale/historical statistic import")
        legacy = spec.get("binding_scope") == "legacy155"
        ctl = q["controller155" if legacy else "controller156"]
        need(
            ctl["controller_query_index"] == qi
            and ctl["controller_next_query_index"] == qi + 1,
            "query ordinal",
        )
        terminal = q["stop_reason"] == "native_terminal"
        paid = spec["arm"] in ("G", "T", "B")
        if terminal:
            need(
                q["evaluator_calls"] == q["iterations"] == 0
                and ctl["memory_admit"] is None
                and q["gate_decision"] is None
                and q["chosen"] is None
                and not q["policy"],
                "terminal work",
            )
            continue
        if paid:
            g = q["gate_decision"]
            need(
                g and g["gate_sha256"] == gate_hashes[spec["arm"]],
                "gate artifact identity",
            )
            need(ctl["controller_applicable"] is True, "paid gate missing")
        else:
            need(
                q["gate_decision"] is None and ctl["controller_applicable"] is False,
                "unexpected gate",
            )
        if legacy:
            continue
        scope = spec.get("binding_scope", "model_gate" if paid else "model")
        need(
            ctl["binding_scope"] == scope
            and ctl["model_bound"] is (scope in ("model", "model_gate"))
            and ctl["gate_bound"] is (scope in ("gate", "model_gate")),
            "binding scope/flags mismatch",
        )
        if ctl["binding_id"] != previous_binding:
            previous_trace = [0.0, 0.0]
            previous_tick = 0
            previous_binding = ctl["binding_id"]
        need(
            ctl["trace_before"] == previous_trace
            and ctl["trace_event_index"] == previous_tick,
            "trace reset/lag mismatch",
        )
        if spec["arm"] in ("T", "B"):
            raw = ctl["feature_vector_before_blinding"]
            used = ctl["feature_vector_used"]
            need(
                len(raw) == len(used) == 14 and raw[-2:] == previous_trace,
                "trace feature identity",
            )
            need(
                all(math.isfinite(v) and -16 <= v <= 16 for v in raw),
                "trace features nonfinite/out of range",
            )
            need(
                used == raw if spec["arm"] == "T" else used == raw[:-2] + [0.0, 0.0],
                "blind did not only zero lagged trace",
            )
            expected = [
                lam * t
                + (1 - lam)
                * (raw[i] / (1 + abs(raw[i])))
                * (raw[j] / (1 + abs(raw[j])))
                for (i, j), lam, t in zip(((4, 5), (7, 9)), (0.5, 0.9), previous_trace)
            ]
            need(
                ctl["trace_updated"] is True
                and ctl["trace_next_event_index"] == previous_tick + 1,
                "trace clock mismatch",
            )
            need(
                all(abs(a - b) <= 2e-15 for a, b in zip(expected, ctl["trace_after"])),
                "trace recurrence mismatch",
            )
            previous_trace = ctl["trace_after"]
            previous_tick += 1
        else:
            need(
                ctl["trace_updated"] is False
                and ctl["trace_after"] == previous_trace
                and ctl["trace_next_event_index"] == previous_tick,
                "static trace mutation",
            )
    if spec.get("binding_scope") == "legacy155":
        need(not x["binding_events"], "legacy cell unexpectedly bound")
    else:
        events = {}
        previous = None
        for event in x["binding_events"]:
            req, resp = event["request"], event["response"]
            b = resp["binding156"]
            need(
                req["cmd"] == "bind156"
                and resp["ok"] is True
                and b["status"] == "bound",
                "invalid binding receipt",
            )
            bid = b["binding_id"]
            need(
                type(bid) is int
                and bid > 0
                and bid not in events
                and resp["binding_id"] == bid,
                "binding receipt identity",
            )
            need(
                b["replaced_binding_id"] == previous
                and b["trace_reset"] is True
                and b["trace_state"] == [0.0, 0.0]
                and b["trace_event_index"] == 0,
                "binding reset receipt",
            )
            need(b["scope"] == req["scope"], "binding request scope")
            events[bid] = b
            previous = bid
        used = {}
        for qi, q in enumerate(x["queries"]):
            if q["stop_reason"] == "native_terminal":
                continue
            ctl = q["controller156"]
            bid = ctl["binding_id"]
            need(bid in events, "query uses unreceipted binding")
            b = events[bid]
            if bid not in used:
                need(b["query_index156"] == qi, "binding ordinal mismatch")
                used[bid] = qi
            for field in ("model_bound", "gate_bound"):
                need(ctl[field] is b[field], "binding flag receipt mismatch")
            need(ctl["binding_scope"] == b["scope"], "binding query scope mismatch")
        need(set(events) == set(used), "unused or missing binding receipt")
    return True


def cost_pair(candidate, baseline, candidate_identity, baseline_identity, comparison):
    a, b = candidate["cell"], baseline["cell"]
    for k in ("kind", "window", "lane", "context", "queries", "cap", "resource"):
        need(a[k] == b[k], "unmatched cost pair " + k)
    need(len(candidate["queries"]) == len(baseline["queries"]), "query count differs")
    per = []
    for i, (qa, qb) in enumerate(zip(candidate["queries"], baseline["queries"])):
        per.append(
            {
                "query": i,
                "policy_equal": qa["policy"] == qb["policy"],
                "chosen_equal": qa["chosen"] == qb["chosen"],
                "root_value_equal": qa["root_value"] == qb["root_value"],
                "model_identity_equal": qa["client_model_identity"]
                == qb["client_model_identity"],
                "logical_iterations_equal": qa["iterations"] == qb["iterations"],
                "candidate_iterations": qa["iterations"],
                "baseline_iterations": qb["iterations"],
                "candidate_evaluator_calls": qa["evaluator_calls"],
                "baseline_evaluator_calls": qb["evaluator_calls"],
            }
        )
    keys = (
        "policy_equal",
        "chosen_equal",
        "root_value_equal",
        "model_identity_equal",
        "logical_iterations_equal",
    )
    equality = {key: all(q[key] for q in per) for key in keys}
    semantic = f"{a['kind']}|{a['lane']}|{a['context']}|n{a['queries']}|{a['cap']}|{a['resource']}|{comparison}"
    cpu = candidate["allin_cpu_ns"] / baseline["allin_cpu_ns"]
    saved = baseline["allin_cpu_ns"] - candidate["allin_cpu_ns"]
    result = {
        "id": f"w{a['window']}|{semantic}",
        "measurement_id": f"w{a['window']}|{semantic}",
        "semantic_id": semantic,
        "window": a["window"],
        "kind": a["kind"],
        "lane": a["lane"],
        "family": family(a["lane"]),
        "context": a["context"],
        "queries": a["queries"],
        "cap": a["cap"],
        "resource": a["resource"],
        "comparison": comparison,
        "candidate_id": a["id"],
        "base_id": b["id"],
        "candidate_raw": candidate_identity,
        "baseline_raw": baseline_identity,
        "raw_sha256": {
            "candidate": candidate_identity["sha256"],
            "baseline": baseline_identity["sha256"],
        },
        "candidate_allin_cpu_ns": candidate["allin_cpu_ns"],
        "baseline_allin_cpu_ns": baseline["allin_cpu_ns"],
        "cpu_ratio": cpu,
        "log2_cpu_ratio": math.log2(cpu),
        "wall_ratio": candidate["allin_wall_ns"] / baseline["allin_wall_ns"],
        "whole_session_saving_ns": saved,
        "cpu_saving_ns_per_query": saved / a["queries"],
        "candidate_physical_calls": candidate["physical_calls"],
        "baseline_physical_calls": baseline["physical_calls"],
        "candidate_logical_iterations": candidate["logical_iterations"],
        "baseline_logical_iterations": baseline["logical_iterations"],
        "physical_ratio": candidate["physical_calls"]
        / max(1, baseline["physical_calls"]),
        "logical_ratio": candidate["logical_iterations"]
        / max(1, baseline["logical_iterations"]),
        "fixed_logical": a["resource"] == "fixed_logical",
        "query_equality": equality,
        "per_query_equality": per,
        "fixed_logical_parity": a["resource"] == "fixed_logical"
        and all(equality.values()),
        "chosen_disagreements": sum(not x["chosen_equal"] for x in per),
        "binding_scopes": {
            "candidate": a.get("binding_scope"),
            "baseline": b.get("binding_scope"),
        },
        "cost_scope": "complete process lifetime including binding/destruction plus client CPU once; nested timers not added",
    }
    result["pair_sha256"] = digest(result["raw_sha256"])
    return result


def summarize_cost(pairs, lanes):
    output = {}
    for resource in ("fixed_logical", "cpu"):
        output[resource] = {}
        for comparison in sorted(
            {p["comparison"] for p in pairs if p["resource"] == resource}
        ):
            rows = [
                p
                for p in pairs
                if p["resource"] == resource and p["comparison"] == comparison
            ]
            a = macro(rows, "log2_cpu_ratio", expected_lanes=lanes)
            a["macro_cpu_geomean_ratio"] = 2 ** a["macro"]
            a["family_cpu_geomean_ratio"] = {f: 2**v for f, v in a["families"].items()}
            a["windows"] = {
                str(w): 2
                ** macro(
                    [p for p in rows if p["window"] == w],
                    "log2_cpu_ratio",
                    expected_lanes=lanes,
                )["macro"]
                for w in sorted({p["window"] for p in rows})
            }
            a["episodes"] = {
                f"{ctx}|n{n}": {
                    "cpu_geomean_ratio": 2
                    ** macro(
                        [p for p in rows if (p["context"], p["queries"]) == (ctx, n)],
                        "log2_cpu_ratio",
                        expected_lanes=lanes,
                    )["macro"],
                    "whole_session_saving_ns": macro(
                        [p for p in rows if (p["context"], p["queries"]) == (ctx, n)],
                        "whole_session_saving_ns",
                        expected_lanes=lanes,
                    )["macro"],
                }
                for ctx, n in sorted({(p["context"], p["queries"]) for p in rows})
            }
            a["additive_saving_ns_per_query"] = macro(
                rows, "cpu_saving_ns_per_query", expected_lanes=lanes
            )
            a["fixed_logical_parity_violations"] = [
                p["id"]
                for p in rows
                if resource == "fixed_logical" and not p["fixed_logical_parity"]
            ]
            a["repeated_measurement_scope"] = (
                "two windows are repeated complete-session measurements, not independent strength trials"
            )
            output[resource][comparison] = a
    return output


def group_windows(pairs, windows):
    groups = collections.defaultdict(list)
    for p in pairs:
        groups[p["semantic_id"]].append(p)
    out = []
    for key, rows in sorted(groups.items()):
        need(
            sorted(p["window"] for p in rows) == list(range(windows)),
            "missing or duplicated measurement window",
        )
        out.append(
            {
                "semantic_id": key,
                "lane": rows[0]["lane"],
                "family": rows[0]["family"],
                "comparison": rows[0]["comparison"],
                "resource": rows[0]["resource"],
                "kind": rows[0]["kind"],
                "context": rows[0]["context"],
                "queries": rows[0]["queries"],
                "windows": [p["window"] for p in rows],
                "mean_log2_cpu_ratio": statistics.mean(
                    p["log2_cpu_ratio"] for p in rows
                ),
                "cpu_geomean_ratio": 2
                ** statistics.mean(p["log2_cpu_ratio"] for p in rows),
                "fixed_logical_parity": all(p["fixed_logical_parity"] for p in rows)
                if rows[0]["fixed_logical"]
                else None,
                "measurements": [
                    {
                        "id": p["id"],
                        "candidate_raw": p["candidate_raw"],
                        "baseline_raw": p["baseline_raw"],
                    }
                    for p in rows
                ],
                "independent_trial_count_claim": False,
            }
        )
    return out


def analyze_costs(R, plan, windows):
    raws = {}
    ids = {}
    main = []
    binding = []
    plan_sha = sha(R.PLAN)
    gate_hashes = {
        k: plan[v]
        for k, v in [
            ("G", "gate_sha256"),
            ("T", "trace_gate_sha256"),
            ("B", "blind_gate_sha256"),
        ]
    }
    for w in range(windows):
        for spec in R.cost_specs(w) + R.binding_specs(w):
            path = (
                R.RUN
                / ("cost156" if spec["kind"] == "main" else "binding_cost156")
                / (spec["id"] + ".json")
            )
            x = read(path)
            validate_cost_record(x, spec, plan_sha, plan["binary_sha256"], gate_hashes)
            need(spec["id"] not in raws, "duplicate cost id")
            for qi, q in enumerate(x["queries"]):
                expected = plan["frozen_models"][spec["lane"]][
                    "epoch_D" if qi >= 1 and spec["context"] == "trained_epoch" else "F"
                ]
                need(
                    q["client_model_identity"]["sha256"]
                    == (None if q["stop_reason"] == "native_terminal" else expected),
                    "cost frozen model changed",
                )
            raws[spec["id"]] = x
            ids[spec["id"]] = identity(path)
    grouped = collections.defaultdict(dict)
    for x in raws.values():
        c = x["cell"]
        key = tuple(
            c[k]
            for k in ("kind", "window", "lane", "context", "queries", "cap", "resource")
        )
        label = c.get("binding_scope", c["arm"])
        need(label not in grouped[key], "duplicate paired label")
        grouped[key][label] = x
    for key, bank in grouped.items():
        comparisons = MAIN_COMPARISONS if key[0] == "main" else BINDING_COMPARISONS
        target = main if key[0] == "main" else binding
        for a, b in comparisons:
            aa, bb = bank[a], bank[b]
            target.append(
                cost_pair(
                    aa, bb, ids[aa["cell"]["id"]], ids[bb["cell"]["id"]], a + "/" + b
                )
            )
    need(len(raws) == 2116 * windows, "cost coverage mismatch")
    queries = [q for x in raws.values() for q in x["queries"]]
    diagnostics = {
        "queries": len(queries),
        "stop_reasons": dict(collections.Counter(q["stop_reason"] for q in queries)),
        "terminal_queries": sum(q["stop_reason"] == "native_terminal" for q in queries),
        "binding_events": sum(len(x["binding_events"]) for x in raws.values()),
        "nested_operation_cpu_ns": sum(q["operation_process_cpu_ns"] for q in queries),
        "nested_gate_inference_cpu_ns": sum(
            q["gate_decision"]["gate_inference_cpu_ns"]
            for q in queries
            if q["gate_decision"]
        ),
        "nested_header_cpu_ns": sum(
            q["gate_decision"]["header_cpu_ns"] for q in queries if q["gate_decision"]
        ),
        "nested_gate_load_cpu_ns": sum(
            q["gate_decision"]["gate_artifact_load_cpu_ns"]
            for q in queries
            if q["gate_decision"]
        ),
        "scope": "nested diagnostics only; never added to complete CPU. Memory gauges and cumulative counters are not unique additive allocations.",
    }
    mkeys = sorted(
        {k for q in queries for k, v in q["memory"].items() if type(v) in (int, float)}
    )
    diagnostics["memory_observations"] = {
        k: {
            "maximum": max(q["memory"].get(k, 0) for q in queries),
            "mean": statistics.mean(q["memory"].get(k, 0) for q in queries),
            "observations": len(queries),
        }
        for k in mkeys
    }
    return {
        "cells": len(raws),
        "main_cells": 1380 * windows,
        "binding_cells": 736 * windows,
        "main_pairs": main,
        "binding_pairs": binding,
        "main_summary": summarize_cost(main, R.lanes()),
        "binding_summary": summarize_cost(binding, R.lanes()),
        "repeated_groups": group_windows(main + binding, windows),
        "diagnostics": diagnostics,
        "raw": ids,
    }


def learning_pair(a, b, context_a, context_b, comparison, lane, seed):
    need(a["initial_sha256"] == b["initial_sha256"], "learning initial model differs")
    ar, br = a["heldout_reference"]["test"], b["heldout_reference"]["test"]
    for r in (ar, br):
        need(
            all(
                math.isfinite(r[k])
                for k in ("loss", "hinge_excess", "raw_class_worst_member_proxy_regret")
            ),
            "nonfinite heldout result",
        )
    ratio = a["train_cpu_ns"] / b["train_cpu_ns"]
    need(ratio > 0, "invalid fit CPU")
    return {
        "id": f"{lane}|{seed}|{comparison}",
        "semantic_id": f"fit|{lane}|{seed}|{comparison}",
        "lane": lane,
        "family": family(lane),
        "seed": seed,
        "comparison": comparison,
        "alias": a["final_sha256"] == b["final_sha256"],
        "candidate_raw": context_a,
        "baseline_raw": context_b,
        "raw_sha256": {
            "candidate": context_a["fit"]["sha256"],
            "baseline": context_b["fit"]["sha256"],
        },
        "candidate_test_base": ar["loss"],
        "baseline_test_base": br["loss"],
        "candidate_test_proxy": ar["raw_class_worst_member_proxy_regret"],
        "baseline_test_proxy": br["raw_class_worst_member_proxy_regret"],
        "base_CE_MSE_improvement": br["loss"] - ar["loss"],
        "hinge_improvement": br["hinge_excess"] - ar["hinge_excess"],
        "proxy_regret_improvement": br["raw_class_worst_member_proxy_regret"]
        - ar["raw_class_worst_member_proxy_regret"],
        "candidate_train_cpu_ns": a["train_cpu_ns"],
        "baseline_train_cpu_ns": b["train_cpu_ns"],
        "train_cpu_ratio": ratio,
        "log2_train_cpu_ratio": math.log2(ratio),
        "candidate_reference_coverage": ar["reference_visited_fraction"],
        "candidate_alias_floor": ar["alias_floor"],
        "candidate_teacher_arm": "G" if a["arm"] in ("D", "P", "Q") else a["arm"],
        "baseline_teacher_arm": "G" if b["arm"] in ("D", "P", "Q") else b["arm"],
        "same_teacher_targets": ("G" if a["arm"] in ("D", "P", "Q") else a["arm"])
        == ("G" if b["arm"] in ("D", "P", "Q") else b["arm"]),
        "same_reference": context_a["teacher"] == context_b["teacher"],
        "same_initial": a["initial_sha256"] == b["initial_sha256"],
        "scope": "test reference is finite-search proxy; no true-Q or generalization theorem; final48 fixed without heldout selection",
    }


def analyze_fits(R, plan):
    import fit156

    sources = {
        key: {"path": str(Path(path).resolve()), "sha256": plan[pk]}
        for key, path, pk in [
            ("fit_module", fit156.__file__, "fit_driver_sha256"),
            ("research_api", R.__file__, "driver_sha256"),
            ("model_helper", R.L.__file__, "helper_sha256"),
        ]
    }
    for item in sources.values():
        need(sha(item["path"]) == item["sha256"], "fit source changed")
    fits = {}
    refs = {}
    checks = []
    attempts = {"P": [], "Q": []}
    for lane in R.lanes():
        tp = R.OUT / "teachers" / (lane + ".json")
        teacher = read(tp)
        need(teacher["plan_sha256"] == sha(R.PLAN), "teacher plan mismatch")
        ordered = R.roots(lane, "train")
        rows = teacher["queries"]
        reference = {q["root_id"]: q for q in rows if q["arm"] == "reference"}
        index = {(q["root_id"], q["arm"]): q for q in rows}
        expected_keys = {
            (r["id"], label) for r in ordered for label in ("F", "M", "G", "T", "B")
        }
        expected_keys |= {
            (r["id"], "reference")
            for split in ("train", "calibration", "test")
            for r in R.roots(lane, split)
        }
        need(
            len(ordered) == 16
            and len(rows) == len(index) == len(expected_keys)
            and set(index) == expected_keys,
            "teacher/root coverage or duplicated row",
        )
        need(
            teacher["teacher_model"]["sha256"] == plan["frozen_models"][lane]["F"]
            and teacher["warmups_per_root"] == 2
            and teacher["warmup_cost_included"] is True,
            "teacher model/warmup contract",
        )
        need(
            set(teacher["lifetimes"]) == {"F", "M", "G", "T", "B", "reference"}
            and all(x["exit_code"] == 0 for x in teacher["lifetimes"].values()),
            "teacher lifetime coverage",
        )
        need(
            teacher["allin_cpu_ns"]
            == teacher["client_cpu_ns"]
            + sum(x["cpu_ns"] for x in teacher["lifetimes"].values()),
            "teacher full CPU double count",
        )
        actions = teacher["teacher_model"]["n_actions"]
        gaps = R.gap_tensors([reference[r["id"]]["proxy"] for r in ordered], actions)
        inputs = {
            label: RF.input_context(
                R.L.tensors(
                    [index[r["id"], label]["target"] for r in ordered], actions
                ),
                gaps,
            )
            for label in ("F", "M", "G", "T", "B")
        }
        for seed in R.SEEDS:
            initial = identity(R.model(lane, seed, "init"))
            for label in R.LABELS:
                mp = R.model(lane, seed, label)
                fp = mp.with_suffix(".fit.json")
                x = read(fp)
                gp = R.OUT / "gradients" / lane / str(seed) / label / "gradients.npz"
                ap = gp.parent / "acceptance.json"
                ids = {
                    "fit": identity(fp),
                    "model": identity(mp),
                    "teacher": identity(tp),
                    "initial": initial,
                    "gradient_archive": identity(gp),
                    "acceptance": identity(ap),
                }
                context = {
                    "lane": lane,
                    "seed": seed,
                    "arm": label,
                    "plan_sha256": sha(R.PLAN),
                    "teacher_sha256": ids["teacher"]["sha256"],
                    "initial_sha256": initial["sha256"],
                    "final_sha256": ids["model"]["sha256"],
                    "model_path": str(mp),
                    "gradient_archive_path": str(gp.resolve()),
                    "gradient_archive_sha256": ids["gradient_archive"]["sha256"],
                    "acceptance_ledger_path": str(ap.resolve()),
                    "acceptance_ledger_sha256": ids["acceptance"]["sha256"],
                }
                gm = fit156.verify_archive(gp)
                ledger = read(ap)
                check = RF.reconcile_fit(
                    x,
                    gm,
                    ledger,
                    label,
                    expected_sources=sources,
                    expected_inputs=inputs["G" if label in ("D", "P", "Q") else label],
                    expected_context=context,
                )
                rawcheck = RF.reconcile_arrays(
                    gp, x, gm, ledger, expected_sha256=ids["gradient_archive"]["sha256"]
                )
                need(
                    x["changed_parameters"] > 0 and x["train_cpu_ns"] > 0,
                    "no actual fit change or CPU",
                )
                checks.append(
                    {
                        "lane": lane,
                        "seed": seed,
                        "arm": label,
                        "context_reconciliation": check,
                        "raw_array_reconciliation": rawcheck,
                        "raw": ids,
                    }
                )
                if label in attempts:
                    attempts[label].extend(ledger["attempts"])
                fits[lane, seed, label] = x
                refs[lane, seed, label] = ids
    need(len(fits) == 368, "fit coverage mismatch")
    pairs = [
        learning_pair(
            fits[lane, seed, a],
            fits[lane, seed, b],
            refs[lane, seed, a],
            refs[lane, seed, b],
            a + "/" + b,
            lane,
            seed,
        )
        for lane in R.lanes()
        for seed in R.SEEDS
        for a, b in LEARNING_COMPARISONS
    ]
    summaries = {}
    for a, b in LEARNING_COMPARISONS:
        comparison = a + "/" + b
        rows = [p for p in pairs if p["comparison"] == comparison]
        summaries[comparison] = {
            k: macro(rows, k, expected_lanes=R.lanes())
            for k in (
                "base_CE_MSE_improvement",
                "hinge_improvement",
                "proxy_regret_improvement",
                "log2_train_cpu_ratio",
            )
        }
        summaries[comparison]["macro_train_cpu_geomean_ratio"] = (
            2 ** summaries[comparison]["log2_train_cpu_ratio"]["macro"]
        )
        summaries[comparison]["aliases"] = sum(p["alias"] for p in rows)
    local = {
        mode: {
            "attempts": len(rows),
            "accepted": sum(r["accepted"] for r in rows),
            "reasons": dict(collections.Counter(r["reason"] for r in rows)),
            "local_nonincrease_violations": 0,
            "scope": "same training batch and this arm own current post-base theta_B only, not heldout/G dominance",
        }
        for mode, rows in attempts.items()
    }
    result = {
        "fits": len(fits),
        "updates_per_fit": 48,
        "total_optimizer_updates": 48 * len(fits),
        "comparisons": summaries,
        "training_cpu_ns_by_arm": {
            a: sum(x["train_cpu_ns"] for (l, s, label), x in fits.items() if label == a)
            for a in R.LABELS
        },
        "extra_head_gradient_calls": sum(
            x["extra_head_gradient_calls"] for x in fits.values()
        ),
        "algebraic_head_pulls": sum(x["algebraic_head_pulls"] for x in fits.values()),
        "local_guards": local,
        "original_gradient_verification": {
            "archives": len(checks),
            "raw_array_bytes": sum(
                x["raw_array_reconciliation"]["raw_array_bytes"] for x in checks
            ),
            "checks": checks,
        },
    }
    return result, pairs, fits, refs


def validate_gate_artifact(artifact, label):
    dim, hidden = (12, 8) if label == "G" else (14, 7)
    need(
        artifact["schema"]
        == (
            "quartz_gate155_tanh12x8_v1"
            if label == "G"
            else "quartz_gate156_paircorr14x7_v1"
        ),
        "gate architecture schema",
    )
    need(
        artifact["input_dimension"] == dim and artifact["hidden_dimension"] == hidden,
        "gate architecture dimensions",
    )
    shapes = {"w1": (hidden, dim), "b1": (hidden,), "w2": (hidden,), "b2": ()}
    parameters = 0
    for key, shape in shapes.items():
        a = np.asarray(artifact[key])
        need(
            a.shape == shape and a.dtype.kind in ("f", "i") and np.isfinite(a).all(),
            "gate actual parameter shape/type/finite",
        )
        parameters += a.size
    need(
        parameters == artifact["trainable_parameters"] == 113,
        "gate actual parameter count",
    )
    need(
        artifact["output_units"] == "milliseconds"
        and artifact["routing_threshold_ms"] == 0
        and artifact["revival_period"] == 16
        and artifact["revival_phase"] == 0,
        "gate routing contract",
    )
    if label in ("T", "B"):
        need(
            artifact["trace_pairs"] == [[4, 5], [7, 9]]
            and artifact["trace_decays"] == [0.5, 0.9]
            and artifact["trace_normalization"] == "softsign_x_over_1_plus_abs_x"
            and artifact["trace_update_clock"] == "successful_active_trace_query"
            and artifact["trace_input_lag"] == 1,
            "gate causal trace contract",
        )
    return {
        "parameters": parameters,
        "input_dimension": dim,
        "hidden_dimension": hidden,
    }


def reconcile_gate_arrays(path, fit, label):
    dim, hidden = (12, 8) if label == "G" else (14, 7)
    shapes = {
        "0.weight": (512, hidden, dim),
        "0.bias": (512, hidden),
        "2.weight": (512, 1, hidden),
        "2.bias": (512, 1),
    }
    need(
        sha(path) == fit["gradient_archive"]["sha256"], "gate gradient archive changed"
    )
    need(
        fit["gradient_archive"]["provenance"]
        == "original backward tensors captured before optimizer mutation",
        "gate gradient provenance",
    )
    need(
        [r["step"] for r in fit["curve"]] == list(range(1, 513)),
        "gate original step sequence",
    )
    arrays = {}
    with np.load(path, allow_pickle=False) as saved:
        need(
            set(saved.files) == set(shapes) == set(fit["gradient_archive"]["tensors"]),
            "gate gradient keys",
        )
        for key, shape in shapes.items():
            a = saved[key]
            meta = fit["gradient_archive"]["tensors"][key]
            need(
                a.shape == shape
                and a.dtype == np.dtype("<f8")
                and np.isfinite(a).all(),
                "gate gradient tensor shape/dtype/finite",
            )
            need(
                meta["shape"] == list(shape)
                and meta["dtype"] == "float64"
                and meta["raw_sha256"] == hashlib.sha256(a.tobytes()).hexdigest(),
                "gate gradient raw identity",
            )
            arrays[key] = a
    maximum = 0.0
    for i, row in enumerate(fit["curve"]):
        norm = math.sqrt(sum(float(np.square(a[i]).sum()) for a in arrays.values()))
        need(
            all(
                type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                for k in ("gradient_l2", "normalized_equal_family_mse")
            ),
            "gate gradient/objective not finite",
        )
        difference = abs(row["gradient_l2"] - norm)
        maximum = max(maximum, difference)
        need(
            difference
            <= 16
            * np.finfo(np.float64).eps
            * 114
            * max(1.0, norm, abs(row["gradient_l2"])),
            "gate raw gradient norm mismatch",
        )
    return {
        "status": "raw_arrays_reconciled",
        "original_steps": 512,
        "named_step_tensors": 512 * 4,
        "raw_array_bytes": sum(a.nbytes for a in arrays.values()),
        "maximum_gradient_norm_difference": maximum,
        "scope": "original array hashes and all recorded norms; no retraining or independent performance evidence",
    }


def analyze_gates(R, plan):
    out = R.RUN / "gate156"
    summary = read(R.D / "GATE_TRAINING156.json")
    acq = read(out / "ACQUISITIONS156.json")
    need(acq["pair_count"] == len(acq["pairs"]) == 1840, "gate pair coverage")
    need(
        sha(out / "ACQUISITIONS156.json") == plan["gate_acquisition_manifest_sha256"],
        "gate acquisition manifest source",
    )
    source_keys = {
        "binary_sha256": "binary_sha256",
        "panel_sha256": "panel_sha256",
        "calibration_sha256": "calibration_sha256",
        "driver_sha256": "gate_driver_sha256",
        "research_driver_sha256": "driver_sha256",
        "scoring_sha256": "scoring_sha256",
        "contract_sha256": "contract_sha256",
    }
    for key, pk in source_keys.items():
        need(acq[key] == plan[pk], "gate acquisition source " + key)
    acquisition_cpu = 0
    raw_pairs = {}
    active = 0
    for sid, entry in acq["pairs"].items():
        p = R.RUN / entry["path"]
        need(sha(p) == entry["sha256"], "gate raw pair changed")
        row = read(p)
        need(
            row["status"] == "completed"
            and row["spec"]["id"] == sid
            and row["failure"] is None,
            "gate pair invalid",
        )
        for key in source_keys:
            need(row["context"][key] == acq[key], "gate pair source " + key)
        need(
            type(row["active_training_row"]) is bool and set(row["arms"]) == {"F", "M"},
            "gate paired acquisition arms",
        )
        active += int(row["active_training_row"])
        raw_pairs[sid] = identity(p)
        for arm in row["arms"].values():
            need(
                arm["native_process"]["exit_code"] == 0,
                "gate acquisition process failed",
            )
            need(
                arm["allin_cpu_ns"]
                == arm["native_process"]["cpu_ns"] + arm["client_cpu_ns"],
                "gate acquisition double count",
            )
            need(
                sha(R.RUN / arm["log_path"]) == arm["log_sha256"],
                "gate acquisition raw log changed",
            )
            acquisition_cpu += arm["allin_cpu_ns"]
        f, m = (row["arms"][label]["final_search"] for label in ("F", "M"))
        need(
            row["full_pair_cpu_difference_ms"]
            == (row["arms"]["F"]["allin_cpu_ns"] - row["arms"]["M"]["allin_cpu_ns"])
            / 1e6,
            "gate full acquisition difference",
        )
        if row["active_training_row"]:
            need(
                row["features"] == f["controller156"]["feature_vector_used"]
                and len(row["features"]) == 14,
                "gate prequery causal input",
            )
            need(
                row["target_ms"]
                == (f["operation_process_cpu_ns"] - m["operation_process_cpu_ns"])
                / 1e6,
                "gate target operation scope",
            )
        else:
            need(
                row["features"] is None
                and row["target_ms"] is None
                and f["stop_reason"] == m["stop_reason"] == "native_terminal",
                "gate terminal exclusion",
            )
    need(
        summary["actual_fits"] == 3
        and summary["actual_updates"] == 1536
        and summary["active_pairs"] == active
        and summary["planned_pairs"] == 1840
        and summary["terminal_no_admission_pairs"] == 1840 - active
        and summary["acquisitions_sha256"] == sha(out / "ACQUISITIONS156.json"),
        "gate training summary reconciliation",
    )
    models = {}
    for label, name in [
        ("G", "GATE156.json"),
        ("T", "TRACE156.json"),
        ("B", "BLIND156.json"),
    ]:
        p = out / (label + ".fit.json")
        fit = read(p)
        artifact = read(out / name)
        need(
            fit["status"] == "completed"
            and fit["updates"] == 512
            and fit["parameters"] == 113,
            "gate fit contract",
        )
        need(
            fit["artifact_sha256"] == sha(out / name)
            and fit["acquisitions_sha256"] == sha(out / "ACQUISITIONS156.json"),
            "gate fit input identity",
        )
        need(
            fit["source_sha256"] == plan["gate_driver_sha256"]
            and fit["rows"] == active,
            "gate fit provenance",
        )
        need(
            fit["arm"] == label
            and fit["optimizer"] == "Adam"
            and fit["lr"] == 0.01
            and fit["dtype"] == "float64"
            and fit["seed"] == 1560501
            and fit["changed_parameters"] > 0
            and fit["train_cpu_ns"] > 0,
            "gate actual fit contract",
        )
        need(fit == summary["models"][label], "gate fit/summary receipt mismatch")
        architecture = validate_gate_artifact(artifact, label)
        gp = R.RUN / fit["gradient_archive"]["path"]
        rawcheck = reconcile_gate_arrays(gp, fit, label)
        models[label] = {
            "fit": identity(p),
            "artifact": identity(out / name),
            "gradient_archive": identity(gp),
            "architecture": architecture,
            "parameters": 113,
            "updates": 512,
            "train_cpu_ns": fit["train_cpu_ns"],
            "training_mse_ms2": fit["training_mse_ms2"],
            "raw_array_reconciliation": rawcheck,
        }
    return {
        "fits": 3,
        "updates": 1536,
        "planned_pairs": 1840,
        "active_pairs": active,
        "terminal_pairs": 1840 - active,
        "models": models,
        "acquisition_pairs": raw_pairs,
        "all_pair_lifetimes_cpu_ns": acquisition_cpu,
        "training_cpu_ns_total": sum(m["train_cpu_ns"] for m in models.values()),
        "setup_cpu_ns": acquisition_cpu
        + sum(m["train_cpu_ns"] for m in models.values()),
        "setup_scope": "sum each pair arm complete CPU once plus three fits; coordinator CPU overlaps client work and is not added; additional panel/calibration not included",
        "architecture_scope": "G12x8 and T/B14x7 all113 parameters; equal count does not establish equal expressive power or cost",
    }


def analyze_games(R, plan, fits):
    games = []
    raw = {}
    for spec in R.game_specs():
        p = R.OUT / "games" / (spec["id"] + ".json")
        x = read(p)
        need(
            x["schema"] == "origin156_game/v1"
            and x["id"] == spec["id"]
            and x["spec"] == spec
            and x["plan_sha256"] == sha(R.PLAN)
            and x["status"] != "running",
            "game spec/completion mismatch",
        )
        ids = x["model_identities"]
        alias = spec["kind"] == "weight" and ids["1"]["sha256"] == ids["-1"]["sha256"]
        need(
            x["alias_null_control"] is alias
            and x["strength_credit_eligible"] is (not alias),
            "game alias eligibility mismatch",
        )
        for side in (1, -1):
            label = (
                spec["candidate"]
                if side == spec["candidate_player"]
                else spec["baseline"]
            )
            expected = (
                fits[spec["lane"], spec["seed"], label]["final_sha256"]
                if spec["kind"] == "weight"
                else plan["frozen_models"][spec["lane"]]["F"]
            )
            need(ids[str(side)]["sha256"] == expected, "game model identity mismatch")
        outcome = x["candidate_outcome"]
        need(
            outcome is None or type(outcome) in (int, float) and outcome in (-1, 0, 1),
            "game outcome invalid",
        )
        if outcome is not None:
            state = x["last_state"]
            need(
                x["status"] == "completed"
                and x["native_process"]["exit_code"] == 0
                and state["terminal"] is True,
                "invalid scored game",
            )
            need(
                outcome == state["outcome_first"] * spec["candidate_player"],
                "outcome perspective mismatch",
            )
            need(
                set(x["native_process"]["processes"]) == {"1", "-1"}
                and all(
                    v["exit_code"] == 0
                    for v in x["native_process"]["processes"].values()
                ),
                "scored game failed player process",
            )
        else:
            need(x["status"] != "completed", "unclassified missing terminal outcome")
        for move in x["moves"]:
            q = move["search"]
            side = str(move["player"])
            need(q["client_model_identity"] == ids[side], "game search model identity")
            need(
                q["physical_budget_used"]
                == q["evaluator_calls"]
                == q["root_evaluator_calls"] + q["iteration_evaluator_calls"],
                "game physical accounting",
            )
            need(
                q["root_visits"] == q["iterations"]
                and 0 <= q["iterations"] <= q["logical_limit"],
                "game fresh root visits",
            )
            for key in (
                "initial_live_visits",
                "initial_live_w",
                "initial_live_m2",
                "historical_visits_imported",
                "stale_evaluator_hits",
            ):
                need(q["memory"][key] == 0, "game stale/historical statistic import")
            label = (
                (
                    spec["candidate"]
                    if move["player"] == spec["candidate_player"]
                    else spec["baseline"]
                )
                if spec["kind"] == "search"
                else "F"
            )
            need(move["arm"] == R.ARMS[label], "game search arm identity")
            if label in ("G", "T", "B"):
                need(
                    q["gate_decision"]["gate_sha256"]
                    == plan[
                        {
                            "G": "gate_sha256",
                            "T": "trace_gate_sha256",
                            "B": "blind_gate_sha256",
                        }[label]
                    ],
                    "game gate artifact identity",
                )
            else:
                need(q["gate_decision"] is None, "game unexpected paid gate")
        games.append(x)
        raw[spec["id"]] = identity(p)
    need(len(games) == 736, "native game coverage")
    summary = {
        kind: {
            comp: game_summary(
                [
                    g
                    for g in games
                    if g["spec"]["kind"] == kind and g["spec"]["comparison"] == comp
                ],
                R.lanes(),
            )
            for comp in sorted(
                {g["spec"]["comparison"] for g in games if g["spec"]["kind"] == kind}
            )
        }
        for kind in ("search", "weight")
    }
    return summary, raw, games


def analyze_external(R):
    out = R.RUN / "external156"
    audit_path = out / "AUDIT156.json"
    summary_path = R.D / "EXTERNAL_RESULTS156.json"
    if not audit_path.exists() or not summary_path.exists():
        return {"status": "not_yet_available", "scientific_credit": False}
    audit = read(audit_path)
    need(
        audit["status"] == "PASS_SCOPED"
        and audit["checked_games"] == 76
        and not audit["errors"],
        "external audit incomplete",
    )
    plan = read(out / "PLAN.json")
    need(
        audit["plan_sha256"] == sha(out / "PLAN.json"),
        "external audit source plan mismatch",
    )
    cells = {c["id"]: c for c in plan["cells"]}
    need(len(cells) == len(plan["cells"]) == 76, "external plan coverage")
    rows = []
    raw = {}
    for item in audit["receipts"]:
        p = Path(item["path"])
        need(sha(p) == item["sha256"], "external receipt changed")
        x = read(p)
        need(
            item["id"] not in raw and x["cell"] == cells[item["id"]],
            "external cell identity/duplicate",
        )
        rows.append(x)
        raw[item["id"]] = identity(p)
    need(len(rows) == 76 and len(raw) == 76, "external receipt coverage")
    summary = read(summary_path)
    by_route = {
        str(route): bounds(
            [
                x
                for x in rows
                if x["cell"].get("engine", x["cell"].get("route")) == route
            ],
            "native_wdl",
        )
        for route in {x["cell"].get("engine", x["cell"].get("route")) for x in rows}
    }
    return {
        "status": "readback_verified_against_scoped_audit",
        "summary": summary,
        "summary_identity": identity(summary_path),
        "audit_identity": identity(audit_path),
        "plan_identity": identity(out / "PLAN.json"),
        "raw": raw,
        "all": bounds(rows, "native_wdl"),
        "routes": by_route,
        "scope": "all compatible inventoried routes; unequal external budget diagnostic, no allocation credit",
    }


def analyze(windows=2, output_dir=None):
    import research156 as R

    need(windows in (1, 2), "windows must be1or2")
    plan = R.guard()
    target = Path(output_dir) if output_dir else R.D
    costs = analyze_costs(R, plan, windows)
    training, learning, fits, fitrefs = analyze_fits(R, plan)
    gates = analyze_gates(R, plan)
    games, gameraw, gamerows = analyze_games(R, plan, fits)
    external = analyze_external(R)
    allpairs = costs["main_pairs"] + costs["binding_pairs"]
    result = {
        "schema": "origin156_reconciled_results/v1",
        "status": "reconciled_descriptive_pilot",
        "analyzer_sha256": sha(__file__),
        "reconciler_sha256": sha(RF.__file__),
        "plan_sha256": sha(R.PLAN),
        "binary_sha256": plan["binary_sha256"],
        "panel_sha256": plan["panel_sha256"],
        "scoring_sha256": plan["scoring_sha256"],
        "contract_sha256": plan["contract_sha256"],
        "allocation_rules_sha256": plan["allocation_rules_sha256"],
        "allocation_driver_sha256": plan["allocation_driver_sha256"],
        "windows": windows,
        "cost_cells": costs["cells"],
        "main_cost_cells": costs["main_cells"],
        "binding_cost_cells": costs["binding_cells"],
        "paired_contrasts": len(allpairs),
        "fixed_logical_equal_contrasts": sum(
            p["fixed_logical_parity"] for p in allpairs
        ),
        "fixed_logical_parity_violations": [
            p["id"]
            for p in allpairs
            if p["fixed_logical"] and not p["fixed_logical_parity"]
        ],
        "cost": costs["main_summary"],
        "binding_cost": costs["binding_summary"],
        "training": training,
        "gates": gates,
        "native_games": games,
        "native_game_total": len(gamerows),
        "external": external,
        "diagnostics": costs["diagnostics"],
        "raw_cost": costs["raw"],
        "raw_games": gameraw,
        "campaign_coverage_complete": windows == 2
        and external["status"] == "readback_verified_against_scoped_audit",
        "interpretation": "finite descriptive pilot; shared models, baselines, openings and repeated windows induce dependence; no Elo, posterior or confidence interval claim; analysis does not re-execute or relabel failures",
    }
    suffix = "WINDOW0" if windows == 1 else "ALL"
    for name, value in [
        ("COST_PAIRS156", costs["main_pairs"]),
        ("BINDING_PAIRS156", costs["binding_pairs"]),
        ("REPEATED_COST_GROUPS156", costs["repeated_groups"]),
        ("LEARNING_PAIRS156", learning),
        ("RESULTS156", result),
    ]:
        save(target / (name + "_" + suffix + ".json"), value)
    if windows == 2:
        save(target / "RESULTS156.json", result)
    print(
        json.dumps(
            {
                "windows": windows,
                "cells": costs["cells"],
                "fits": len(fits),
                "games": len(gamerows),
                "fixed_logical_violations": len(
                    result["fixed_logical_parity_violations"]
                ),
                "external": external["status"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--output-dir")
    a = p.parse_args()
    analyze(a.windows, a.output_dir)
