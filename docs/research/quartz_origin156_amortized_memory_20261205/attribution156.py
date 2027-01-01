#!/usr/bin/env python3
"""Consume C07's measured binding factorial; no new experiment or credit.

Integer doubled Shapley allocations preserve half-nanosecond components.
Normalized summaries are descriptive floating-point ratios of observed costs.
"""

import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path
import analyze156 as A

SCOPES = ("legacy155", "model", "gate", "model_gate")
RESOURCES = ("fixed_logical", "cpu")
LENGTHS = (1, 2, 8, 32)
RATIOS = (
    "phi_model_over_C00",
    "phi_gate_over_C00",
    "saving_over_C00",
    "interaction_over_C00",
)


def doubled_shapley(c00, c10, c01, c11):
    if any(type(x) is not int for x in (c00, c10, c01, c11)):
        raise TypeError("whole-session costs must be integer nanoseconds")
    if min(c00, c10, c01, c11) < 0:
        raise ValueError("whole-session costs must be nonnegative")
    model = (c00 - c10) + (c01 - c11)
    gate = (c00 - c01) + (c10 - c11)
    saving = c00 - c11
    assert model + gate == 2 * saving
    return {
        "twice_phi_model_ns": model,
        "twice_phi_gate_ns": gate,
        "saving_ns": saving,
        "cost_interaction_ns": c00 - c10 - c01 + c11,
        "exact_efficiency_residual_twice_ns": model + gate - 2 * saving,
        "path_marginals_ns": {
            "model_when_gate_off": c00 - c10,
            "model_when_gate_on": c01 - c11,
            "gate_when_model_off": c00 - c01,
            "gate_when_model_on": c10 - c11,
        },
    }


def read_identified(path):
    path = Path(path).resolve(strict=True)
    payload = path.read_bytes()
    return json.loads(payload), {
        "path": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def summarize(rows, lanes):
    return {
        "measured_factorial_groups": len(rows),
        "dimensionless": {
            key: A.macro(rows, key, expected_lanes=lanes) for key in RATIOS
        },
        "negative_model_components": sum(r["twice_phi_model_ns"] < 0 for r in rows),
        "negative_gate_components": sum(r["twice_phi_gate_ns"] < 0 for r in rows),
        "scope_totals": {
            scope: {
                key: sum(r["actual_scope_totals"][scope][key] for r in rows)
                for key in rows[0]["actual_scope_totals"][scope]
            }
            for scope in SCOPES
        },
    }


def collect(R, results_path):
    plan = R.guard()
    plan_id = A.identity(R.PLAN)
    results, results_id = read_identified(results_path)
    assert results["windows"] == 2 and results["cost_cells"] == 4232
    assert results["plan_sha256"] == plan_id["sha256"]
    for key in ("binary_sha256", "panel_sha256", "scoring_sha256", "contract_sha256"):
        assert results[key] == plan[key]
    assert results["analyzer_sha256"] == A.sha(A.__file__)
    assert results["reconciler_sha256"] == A.sha(A.RF.__file__)
    assert A.sha(R.__file__) == plan["driver_sha256"]
    gate_hashes = {
        label: plan[key]
        for label, key in [
            ("G", "gate_sha256"),
            ("T", "trace_gate_sha256"),
            ("B", "blind_gate_sha256"),
        ]
    }
    banks = {}
    raw = {}
    identities = {}
    for window in (0, 1):
        for spec in R.binding_specs(window):
            sid = spec["id"]
            scope = spec["binding_scope"]
            assert sid not in raw and scope in SCOPES and spec["resource"] in RESOURCES
            path = R.RUN / "binding_cost156" / (sid + ".json")
            record, actual_id = read_identified(path)
            expected_id = results["raw_cost"][sid]
            assert Path(expected_id["path"]).resolve(strict=True) == Path(
                actual_id["path"]
            )
            assert expected_id["sha256"] == actual_id["sha256"], (
                "binding raw source changed"
            )
            A.validate_cost_record(
                record, spec, plan_id["sha256"], plan["binary_sha256"], gate_hashes
            )
            for query in record["queries"]:
                expected_model = (
                    None
                    if query["stop_reason"] == "native_terminal"
                    else plan["frozen_models"][spec["lane"]]["F"]
                )
                assert query["client_model_identity"]["sha256"] == expected_model
            key = tuple(
                spec[k]
                for k in ("window", "lane", "context", "queries", "cap", "resource")
            )
            assert scope not in banks.setdefault(key, {})
            banks[key][scope] = sid
            raw[sid] = record
            identities[sid] = actual_id
    assert len(raw) == 1472 and len(banks) == 368
    groups = []
    for key, bank in sorted(banks.items()):
        assert set(bank) == set(SCOPES)
        window, lane, context, queries, cap, resource = key
        costs = {scope: raw[sid]["allin_cpu_ns"] for scope, sid in bank.items()}
        values = doubled_shapley(*(costs[scope] for scope in SCOPES))
        c00 = costs["legacy155"]
        assert c00 > 0
        parity = {}
        for scope in SCOPES[1:]:
            a, b = bank[scope], bank["legacy155"]
            pair = A.cost_pair(
                raw[a], raw[b], identities[a], identities[b], scope + "/legacy155"
            )
            parity[scope] = {
                "query_equality": pair["query_equality"],
                "fixed_logical_parity": pair["fixed_logical_parity"],
                "mismatch_query_indices": [
                    q["query"]
                    for q in pair["per_query_equality"]
                    if not all(q[k] for k in pair["query_equality"])
                ],
            }
        semantic = f"binding-factorial|{lane}|{context}|n{queries}|cap{cap}|{resource}"
        totals = {
            scope: {
                "allin_cpu_ns": raw[sid]["allin_cpu_ns"],
                "native_cpu_ns": raw[sid]["native_process"]["cpu_ns"],
                "client_cpu_ns": raw[sid]["client_cpu_ns"],
                "allin_wall_ns": raw[sid]["allin_wall_ns"],
                "physical_calls": raw[sid]["physical_calls"],
                "logical_iterations": raw[sid]["logical_iterations"],
            }
            for scope, sid in bank.items()
        }
        groups.append(
            {
                "id": f"w{window}|{semantic}",
                "semantic_id": semantic,
                "window": window,
                "lane": lane,
                "family": A.family(lane),
                "context": context,
                "queries": queries,
                "cap": cap,
                "resource": resource,
                "cost_cpu_ns": costs,
                **values,
                "normalization_C00_ns": c00,
                "phi_model_over_C00": values["twice_phi_model_ns"] / (2 * c00),
                "phi_gate_over_C00": values["twice_phi_gate_ns"] / (2 * c00),
                "saving_over_C00": values["saving_ns"] / c00,
                "interaction_over_C00": values["cost_interaction_ns"] / c00,
                "fixed_logical_parity": all(
                    p["fixed_logical_parity"] for p in parity.values()
                )
                if resource == "fixed_logical"
                else None,
                "parity_vs_legacy": parity,
                "actual_scope_totals": totals,
                "raw_cell_ids": bank,
                "raw": {scope: identities[sid] for scope, sid in bank.items()},
            }
        )
    assert collections.Counter(r["resource"] for r in groups) == {
        "fixed_logical": 184,
        "cpu": 184,
    }
    repeated = collections.defaultdict(list)
    for row in groups:
        repeated[row["semantic_id"]].append(row)
    repeated_rows = []
    for semantic, values in sorted(repeated.items()):
        assert sorted(v["window"] for v in values) == [0, 1]
        repeated_rows.append(
            {
                "semantic_id": semantic,
                "lane": values[0]["lane"],
                "resource": values[0]["resource"],
                "queries": values[0]["queries"],
                "measurements": [v["id"] for v in values],
                "windows": [0, 1],
                "normalized_window_mean": {
                    key: statistics.mean(v[key] for v in values) for key in RATIOS
                },
                "independent_trial_count_claim": False,
            }
        )
    assert len(repeated_rows) == 184
    summaries = {}
    for resource in RESOURCES:
        rows = [r for r in groups if r["resource"] == resource]
        summaries[resource] = {
            "overall": summarize(rows, R.lanes()),
            "by_length": {
                str(n): summarize([r for r in rows if r["queries"] == n], R.lanes())
                for n in LENGTHS
            },
            "by_window": {
                str(w): summarize([r for r in rows if r["window"] == w], R.lanes())
                for w in (0, 1)
            },
        }
    return {
        "schema": "origin156_binding_attribution/v1",
        "status": "observed_cost_tables_reconciled",
        "theory_candidate": "N156-C07",
        "source_identities": {
            "consumer": A.identity(__file__),
            "analyzer": A.identity(A.__file__),
            "fit_reconciler_dependency": A.identity(A.RF.__file__),
            "research_driver": A.identity(R.__file__),
            "plan": plan_id,
            "contract": A.identity(R.CONTRACT),
            "results": results_id,
        },
        "plan_sha256": plan_id["sha256"],
        "binary_sha256": plan["binary_sha256"],
        "panel_sha256": plan["panel_sha256"],
        "raw_input_identities": identities,
        "raw_cells": 1472,
        "factorial_groups": 368,
        "fixed_logical_groups": 184,
        "cpu_groups": 184,
        "semantic_contexts": 184,
        "windows": [0, 1],
        "groups": groups,
        "repeated_contexts": repeated_rows,
        "summary": summaries,
        "actual_all_binding_cells_cpu_ns": sum(x["allin_cpu_ns"] for x in raw.values()),
        "exact_integer_efficiency_verified": all(
            r["exact_efficiency_residual_twice_ns"] == 0 for r in groups
        ),
        "fixed_logical_parity_violations": [
            r["id"] for r in groups if r["fixed_logical_parity"] is False
        ],
        "definitions": {
            "C00": "legacy155",
            "C10": "model",
            "C01": "gate",
            "C11": "model_gate",
            "positive_component": "observed CPU saving",
            "twice_phi_model_ns": "(C00-C10)+(C01-C11)",
            "twice_phi_gate_ns": "(C00-C01)+(C10-C11)",
            "cost_interaction_ns": "C00-C10-C01+C11",
            "normalization": "each component divided by its own matched C00; no clipping",
            "aggregation": "within-lane arithmetic mean, equal lanes within each family, equal six-family mean",
            "cost_scope": "native full process lifetime plus client CPU once; nested timers are not added",
            "wall_total_scope": "sum of distinct cell wall durations, not total campaign elapsed time",
        },
        "limitations": [
            "C00 runs legacy155 implementation: version/bookkeeping differences confound pure component interpretation.",
            "This is a decomposition of observed costs, not a causal mechanism or positive-savings guarantee.",
            "CPU-limited tables can have different realized work and outputs; their decomposition is not equal-work speedup.",
            "Repeated windows are repeated measurements of one semantic context, not independent trials.",
            "Integer efficiency is exact; normalized ratios and displayed arithmetic means use floating point.",
        ],
        "allocation_credit": False,
        "new_scientific_trials": 0,
        "new_native_queries": 0,
        "new_games": 0,
        "new_fits": 0,
    }


def markdown(result, json_identity):
    lines = [
        "# Origin156 binding cost attribution",
        "",
        "Observed complete-cost decomposition for N156-C07; no new experiment or allocation credit.",
        "",
        f"{result['raw_cells']} distinct raw cells form {result['factorial_groups']} four-scope tables: "
        "184 fixed-logical and 184 CPU-limited. Windows 0 and 1 repeat 184 semantic contexts.",
        "",
        "Scopes are C00=legacy155, C10=model, C01=gate, C11=model_gate. All costs include the native process lifetime and client CPU once.",
        "",
        r"\[2\phi_M=(C_{00}-C_{10})+(C_{01}-C_{11}),\quad 2\phi_G=(C_{00}-C_{01})+(C_{10}-C_{11}).\]",
        "",
        "Every table satisfies the integer identity `2phi_M + 2phi_G = 2(C00-C11)`. Negative components are preserved.",
        "",
        f"Fixed-logical tables with a parity violation: **{len(result['fixed_logical_parity_violations'])}**. "
        "Parity compares policy, chosen move, value, model identity and logical work against legacy155 for all three other scopes.",
        "",
        "## Equal-family normalized means",
        "",
        "Each cell is normalized by its own C00 before aggregation. Values below are dimensionless; multiply by 100 for percent of baseline CPU.",
        "",
        "| Resource | Queries | Tables | Model/C00 | Gate/C00 | Saving/C00 | Interaction/C00 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for resource in RESOURCES:
        for n in LENGTHS:
            summary = result["summary"][resource]["by_length"][str(n)]
            values = [summary["dimensionless"][key]["macro"] for key in RATIOS]
            lines.append(
                f"| {resource} | {n} | {summary['measured_factorial_groups']} | "
                + " | ".join(f"{v:.9g}" for v in values)
                + " |"
            )
    lines += [
        "",
        "## Family means by length",
        "",
        "| Resource | Queries | Family | Model/C00 | Gate/C00 | Saving/C00 | Interaction/C00 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for resource in RESOURCES:
        for n in LENGTHS:
            d = result["summary"][resource]["by_length"][str(n)]["dimensionless"]
            for family in A.FAMILIES:
                lines.append(
                    f"| {resource} | {n} | {family} | "
                    + " | ".join(f"{d[k]['families'][family]:.9g}" for k in RATIOS)
                    + " |"
                )
    lines += [
        "",
        "## Scope and source identities",
        "",
        f"Total paid CPU across the 1472 distinct binding cells: `{result['actual_all_binding_cells_cpu_ns']}` ns. "
        "This sum counts each measured cell once; it is not the Shapley saving.",
        "",
    ]
    lines += ["- " + text for text in result["limitations"]]
    lines += [
        "",
        "The JSON retains every raw path/SHA, four actual integer costs, work totals, exact doubled components, "
        "path marginals, parity diagnostics and both measurement windows. No confidence interval or causal effect is inferred.",
        "",
        f"JSON SHA256: `{json_identity['sha256']}`",
        "",
        "| Source | SHA256 |",
        "| --- | --- |",
    ]
    lines += [
        f"| {key} | `{item['sha256']}` |"
        for key, item in result["source_identities"].items()
    ]
    return "\n".join(lines) + "\n"


def self_check():
    cases = [
        (100, 80, 90, 60),
        (100, 130, 20, 80),
        (10, 10, 9, 9),
        (2**60 + 3, 2**60 + 2, 2**60 + 4, 2**60 + 2),
        (0, 0, 0, 0),
    ]
    for values in cases:
        r = doubled_shapley(*values)
        swapped = doubled_shapley(values[0], values[2], values[1], values[3])
        assert r["twice_phi_model_ns"] == swapped["twice_phi_gate_ns"]
        assert r["twice_phi_gate_ns"] == swapped["twice_phi_model_ns"]
    harmful = doubled_shapley(*cases[1])
    assert harmful["twice_phi_model_ns"] == -90 and harmful["saving_ns"] == 20
    assert doubled_shapley(*cases[2])["twice_phi_model_ns"] == 0
    odd = doubled_shapley(*cases[3])
    assert (odd["twice_phi_model_ns"], odd["twice_phi_gate_ns"]) == (3, -1)
    for bad, error in [
        ((-1, 0, 0, 0), ValueError),
        ((1.0, 0, 0, 0), TypeError),
        ((True, 0, 0, 0), TypeError),
    ]:
        try:
            doubled_shapley(*bad)
        except error:
            pass
        else:
            raise AssertionError("invalid exact cost accepted")
    return {
        "status": "finite_algebra_verified",
        "constructed_tables": len(cases),
        "source_sha256": A.sha(__file__),
        "large_integer_half_nanosecond_case": odd,
        "negative_component_positive_total_case": harmful,
        "scientific_data": False,
        "new_native_queries": 0,
        "new_games": 0,
        "new_fits": 0,
    }


def main():
    if not __debug__:
        raise RuntimeError("attribution must not run with Python -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--results")
    parser.add_argument("--output-dir")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check(), sort_keys=True))
        return
    import research156 as R

    result = collect(R, Path(args.results) if args.results else R.D / "RESULTS156.json")
    out = Path(args.output_dir) if args.output_dir else R.D
    out.mkdir(parents=True, exist_ok=True)
    path = out / "BINDING_ATTRIBUTION156.json"
    A.save(path, result)
    md = out / "BINDING_ATTRIBUTION156.md"
    temporary = md.with_name(md.name + ".partial")
    temporary.write_text(markdown(result, A.identity(path)))
    temporary.replace(md)
    print(
        json.dumps(
            {
                "status": result["status"],
                "groups": result["factorial_groups"],
                "fixed_logical_parity_violations": len(
                    result["fixed_logical_parity_violations"]
                ),
                "json": A.identity(path),
                "markdown": A.identity(md),
                "allocation_credit": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
