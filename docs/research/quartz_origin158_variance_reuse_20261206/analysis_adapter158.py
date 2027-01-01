"""Strict adapters from the frozen158 head/engine summaries to typed events.

Only declared direct consumers receive performance scores. All secondary arms,
model-byte aliases, external routes, and resource limits remain visible.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from harness158 import (
    ContractError,
    DIRECT_CONSUMERS,
    canonical,
    file_record,
    finite,
    read,
    verify_sources,
)

EXPECTED_SEEDS = {1585101, 1585103, 1585107}
HEAD_ARMS = {
    "uniform1",
    "fullbatch",
    "fresh4",
    "stale4",
    "cv_fixed1",
    "cv_adaptive1",
    "cv_damped1",
}


def atom(reference, role, component_id):
    return {**reference, "role": role, "component_id": str(component_id)}


def unique_atoms(atoms):
    return sorted({canonical(a): a for a in atoms}.values(), key=canonical)


def same_number(left, right, label, tolerance=2e-12):
    left, right = finite(left, label), finite(right, label)
    if abs(left - right) > tolerance * max(1.0, abs(left), abs(right)):
        raise ContractError(f"summary arithmetic changed: {label}: {left} != {right}")


def index_unique(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        if key in result:
            raise ContractError(f"duplicate paired observation: {key}")
        result[key] = row
    return result


def family_macro(
    rows,
    value,
    *,
    expected_lanes=23,
    expected_families=6,
    require_full=True,
    require_seeds=True,
):
    """Average repeated observations within seed, then lane, then family."""
    if not rows:
        raise ContractError("cannot aggregate an empty finite panel")
    by_lane = defaultdict(list)
    for row in rows:
        by_lane[row["lane"]].append(row)
    lane_values, lane_families, counts = {}, {}, {}
    for lane, selected in sorted(by_lane.items()):
        families = {r["family"] for r in selected}
        if len(families) != 1:
            raise ContractError(f"lane has multiple game families: {lane}")
        lane_families[lane] = next(iter(families))
        by_seed = defaultdict(list)
        for row in selected:
            by_seed[row["seed"]].append(finite(value(row), "paired estimand"))
        if require_seeds and set(by_seed) != EXPECTED_SEEDS:
            raise ContractError(f"seed roster mismatch for {lane}")
        seed_values = {
            str(seed): math.fsum(values) / len(values)
            for seed, values in sorted(by_seed.items())
        }
        lane_values[lane] = math.fsum(seed_values.values()) / len(seed_values)
        counts[lane] = {
            "rows": len(selected),
            "seed_means": seed_values,
            "rows_per_seed": {str(k): len(v) for k, v in sorted(by_seed.items())},
        }
    grouped = defaultdict(list)
    for lane, number in lane_values.items():
        grouped[lane_families[lane]].append(number)
    family_values = {
        family: math.fsum(values) / len(values)
        for family, values in sorted(grouped.items())
    }
    full = (
        len(lane_values) == expected_lanes and len(family_values) == expected_families
    )
    if require_full and not full:
        raise ContractError("declared23-lane/six-family panel is incomplete")
    number = math.fsum(family_values.values()) / len(family_values)
    return {
        "gain": number,
        "lower": number,
        "upper": number,
        "bounds_kind": "finite_panel_point",
        "lane_values": lane_values,
        "family_values": family_values,
        "lane_count": len(lane_values),
        "family_count": len(family_values),
        "all_declared_lanes_and_families": full,
        "counts": counts,
        "aggregation": "mean observations within seed, mean seeds within lane, equal lanes within family, equal observed families",
        "independent_trials": False,
    }


def make_event(
    key,
    namespace,
    unit,
    context,
    consumer,
    panel,
    components,
    summary_ref,
    resource_contract,
    workload_contract,
    *,
    diagnostic=False,
    eligibility=None,
    comparison=None,
    estimand=None,
):
    cid = DIRECT_CONSUMERS.get(consumer)
    diagnostic = diagnostic or cid is None
    return {
        "origin": 158,
        "key": key,
        "namespace": namespace,
        "unit": unit,
        "context": context,
        "semantic_consumer": consumer,
        "candidate_id": cid,
        "comparison": comparison or key,
        "estimand": estimand or key,
        "resource_contract": resource_contract,
        "workload_contract": workload_contract,
        "panel": panel,
        "raw_components": unique_atoms(components),
        "source_summaries": [summary_ref],
        "diagnostic": diagnostic,
        "evidence_status": "diagnostic" if diagnostic else "finite_empirical_panel",
        "correlation_group": workload_contract["shared_baseline"],
        "eligibility": eligibility or {},
        "independent_replication_claim": False,
    }


def check_macro(recorded, computed, name):
    same_number(recorded["value"], computed["gain"], name)
    if set(recorded["lane_means"]) != set(computed["lane_values"]):
        raise ContractError("recorded lane roster differs from independent aggregation")
    if set(recorded["family_means"]) != set(computed["family_values"]):
        raise ContractError(
            "recorded family roster differs from independent aggregation"
        )
    for lane, value in computed["lane_values"].items():
        same_number(recorded["lane_means"][lane], value, name + "/" + lane)
    for family, value in computed["family_values"].items():
        same_number(recorded["family_means"][family], value, name + "/" + family)


def bind_head_resources(head):
    """Bind per-input CPU thresholds to fixed calibration and raw invocations."""
    plan = read(head["plan"]["path"])
    contract = read(plan["contract"]["path"])
    if plan["study"] != contract:
        raise ContractError("head plan study differs from its frozen contract")
    budget_rule = "max(0.02,median(three uniform4 fixed-update whole-child CPU observations for the same input))"
    if (
        contract["fixed_updates"] != 96
        or contract["cpu_update_cap"] != 4096
        or contract["cpu_budget_rule"] != budget_rule
    ):
        raise ContractError("head fixed-update or CPU-budget contract changed")
    inputs = index_unique(read(head["input_manifest"]["path"])["inputs"], ("key",))
    inputs = {key[0]: row for key, row in inputs.items()}
    calibration = read(head["budgets"]["path"])
    if calibration["schema"] != "origin158_cpu_calibration/v1":
        raise ContractError("head CPU calibration schema changed")
    if calibration["fixed_timing"] != head["fixed_timing"]:
        raise ContractError("CPU calibration is not bound to this fixed timing source")
    if (
        len(inputs) != 69
        or set(calibration["budgets"]) != set(inputs)
        or set(calibration["observations"]) != set(inputs)
    ):
        raise ContractError("head calibration/input roster mismatch")
    for key, values in calibration["observations"].items():
        if len(values) != 3 or any(
            finite(v, "calibration whole-child CPU") <= 0 for v in values
        ):
            raise ContractError(
                "CPU calibration needs three positive uniform4 observations"
            )
        same_number(
            calibration["budgets"][key],
            max(0.02, sorted(values)[1]),
            "fixed uniform4 median CPU budget",
        )
    invocations, references, fixed_baseline = {}, {}, {}
    for comparison in head["comparisons"]:
        mode, arm = comparison["mode"], comparison["candidate"]
        for row in comparison["paired_rows"]:
            key = row["input_key"]
            if key not in inputs or any(
                row[field] != inputs[key][field] for field in ("lane", "family", "seed")
            ):
                raise ContractError(
                    "head row does not match the immutable input manifest"
                )
            expected_budget = 0.0 if mode == "fixed" else calibration["budgets"][key]
            limit = (
                contract["fixed_updates"]
                if mode == "fixed"
                else contract["cpu_update_cap"]
            )
            for label, named_arm in (("candidate", arm), ("baseline", "uniform4")):
                reference = row[label + "_receipt"]
                path = reference["path"]
                if path in references and references[path] != reference:
                    raise ContractError(
                        "one invocation path has inconsistent source identities"
                    )
                references[path] = reference
                if path not in invocations:
                    invocations[path] = read(path)
                source = invocations[path]
                cell = source["cell"]
                if (
                    source["schema"] != "origin158_head_invocation/v1"
                    or source["status"] != "completed"
                    or source["plan_sha256"] != head["plan"]["sha256"]
                    or source["input_sha256"] != inputs[key]["binary_input"]["sha256"]
                ):
                    raise ContractError(
                        "head invocation does not match its frozen plan/input"
                    )
                expected_cell = {
                    "mode": mode,
                    "window": row["window"],
                    "input_key": key,
                    "arm": named_arm,
                    "updates": limit,
                }
                if any(cell[field] != value for field, value in expected_cell.items()):
                    raise ContractError(
                        "paired head row is bound to a different invocation cell"
                    )
                same_number(
                    cell["budget"], expected_budget, "requested invocation CPU budget"
                )
                native = source["native"]
                same_number(
                    native["requested_cpu_seconds"],
                    expected_budget,
                    "native requested CPU budget",
                )
                updates = native["updates"]
                if (
                    isinstance(updates, bool)
                    or not isinstance(updates, int)
                    or not 0 <= updates <= limit
                ):
                    raise ContractError(
                        "head update count lies outside its declared cap"
                    )
                if row[label + "_updates"] != updates:
                    raise ContractError(
                        "head summary update count differs from the invocation"
                    )
                expected_stop = (
                    "fixed_count"
                    if mode == "fixed"
                    else "update_cap"
                    if updates == limit
                    else "cpu_budget"
                )
                if native["stop_reason"] != expected_stop:
                    raise ContractError(
                        "head stop reason is inconsistent with its resource contract"
                    )
                same_number(
                    row[label + "_cpu_seconds"],
                    source["whole_child_cpu_seconds"],
                    "paired whole-child CPU source",
                )
                if row[label + "_weights"] != source["weights"]:
                    raise ContractError(
                        "paired head weights do not match the invocation output"
                    )
                if mode == "cpu":
                    overrun = source["whole_child_cpu_seconds"] - expected_budget
                    same_number(
                        source["actual_cpu_minus_requested"],
                        overrun,
                        "source CPU threshold difference",
                    )
                    if label == "candidate":
                        same_number(
                            row["actual_cpu_minus_requested"],
                            overrun,
                            "paired CPU threshold difference",
                        )
                elif (
                    source["actual_cpu_minus_requested"] is not None
                    or row["actual_cpu_minus_requested"] is not None
                ):
                    raise ContractError(
                        "fixed-update run cannot claim a requested CPU threshold"
                    )
                if mode == "fixed" and label == "baseline":
                    fixed_baseline[key, row["window"]] = source[
                        "whole_child_cpu_seconds"
                    ]
    for key, values in calibration["observations"].items():
        recorded = sorted(fixed_baseline[key, window] for window in (0, 1, 2))
        for observed, source in zip(sorted(values), recorded):
            same_number(observed, source, "calibration source uniform4 observation")
    return contract, calibration, plan["contract"]


def head_events(head, reference):
    if head["schema"] != "origin158_native_head_analysis/v1":
        raise ContractError("head analysis schema changed")
    contract, calibration, contract_ref = bind_head_resources(head)
    comparisons = index_unique(head["comparisons"], ("mode", "candidate"))
    if set(comparisons) != {
        (mode, arm) for mode in ("fixed", "cpu") for arm in HEAD_ARMS
    }:
        raise ContractError("head eight-arm/two-resource contract is incomplete")
    events, diagnostics = [], {}
    for (mode, arm), comparison in sorted(comparisons.items()):
        if comparison["baseline"] != "uniform4":
            raise ContractError("head baseline changed")
        rows = comparison["paired_rows"]
        index_unique(rows, ("lane", "seed", "window"))
        if len(rows) != 207:
            raise ContractError("head comparison must contain69 inputs times3 windows")
        for row in rows:
            if row["window"] not in (0, 1, 2):
                raise ContractError("unexpected timing window")
            baseline = finite(row["baseline_cpu_seconds"], "baseline whole-child CPU")
            candidate = finite(
                row["candidate_cpu_seconds"], "candidate whole-child CPU"
            )
            if baseline <= 0 or candidate < 0:
                raise ContractError("invalid head CPU denominator")
            ratio = candidate / baseline
            same_number(row["cpu_ratio"], ratio, "head CPU ratio")
            same_number(row["cpu_saving"], 1 - ratio, "head CPU saving")
            loss_f, loss_c = (
                finite(row["baseline_test_ce"], "F CE"),
                finite(row["candidate_test_ce"], "C CE"),
            )
            if loss_f <= 0:
                raise ContractError("relative CE requires a strictly positive baseline")
            same_number(row["test_ce_gain"], loss_f - loss_c, "head CE gain")
            same_number(
                row["relative_test_ce_gain"],
                (loss_f - loss_c) / loss_f,
                "relative head CE gain",
            )
            if mode == "fixed" and (
                row["candidate_updates"] != 96 or row["baseline_updates"] != 96
            ):
                raise ContractError("fixed96 trajectory count changed")
        context = "head_fixed96" if mode == "fixed" else "head_cpu_limited"
        consumer = "head158:" + arm
        components = []
        for row in rows:
            key = f"{mode}/{row['lane']}/{row['seed']}/{row['window']}"
            for label in ("candidate", "baseline"):
                components.append(
                    atom(
                        row[label + "_receipt"],
                        label + "_head_invocation",
                        key + "/" + label,
                    )
                )
                components.append(
                    atom(
                        row[label + "_weights"],
                        label + "_final_head",
                        key + "/" + label + "/weights",
                    )
                )
        resource = {
            "mode": context,
            "fixed_updates": 96 if mode == "fixed" else None,
            "cpu_scope": "whole child process; prepared input acquisition separately retained",
            "stop": "fixed count"
            if mode == "fixed"
            else "pre-draw CPU clock plus atomic completion/serialization",
            "initialization_and_snapshot_costs_in_child": True,
            "frozen_head_contract_sha256": contract_ref["sha256"],
            "head_plan_sha256": head["plan"]["sha256"],
            "cpu_budget_calibration_sha256": head["budgets"]["sha256"]
            if mode == "cpu"
            else None,
            "cpu_update_cap": contract["cpu_update_cap"] if mode == "cpu" else None,
            "clock_stop_rule": contract["clock_stop_rule"],
        }
        workload = {
            "lanes": 23,
            "families": 6,
            "seeds": sorted(EXPECTED_SEEDS),
            "timing_windows": 3,
            "shared_baseline": "head158/uniform4/" + mode,
            "input_manifest_sha256": head["input_manifest"]["sha256"],
            "learning_replicates": "three initial seeds; fixed-mode timing windows repeat the same trajectory",
        }
        for field, namespace, unit in (
            ("cpu_saving", "cost", "dimensionless_relative_cpu_saving"),
            ("test_ce_gain", "learning", "nats_per_root"),
        ):
            panel = family_macro(rows, lambda r, name=field: r[name])
            check_macro(comparison[field], panel, mode + "/" + arm + "/" + field)
            event = make_event(
                f"head/{mode}/{arm}/uniform4/{field}",
                namespace,
                unit,
                context,
                consumer,
                panel,
                components,
                reference,
                resource,
                workload,
                comparison=arm + "/uniform4",
                estimand="six_family_macro_" + field,
                eligibility={"all_required_families": panel["family_count"] == 6},
            )
            events.append(event)
        diagnostics[f"{mode}/{arm}"] = {
            "cpu_ratio": comparison["cpu_ratio"],
            "relative_test_ce_gain": comparison["relative_test_ce_gain"],
            "performance_consumer": DIRECT_CONSUMERS.get(consumer),
            "observations": len(rows),
            "independent_replications": None,
        }
        if mode == "cpu" and arm == "cv_adaptive1":

            def overshoot(row):
                difference = finite(row["actual_cpu_minus_requested"], "CPU overrun")
                budget = calibration["budgets"][row["input_key"]]
                if budget <= 0:
                    raise ContractError("nonpositive authoritative CPU budget")
                return -max(0.0, difference) / budget

            panel = family_macro(rows, overshoot)
            events.append(
                make_event(
                    "head/cpu/cv_adaptive1/observed_atomic_overshoot",
                    "stopping",
                    "dimensionless_budget_overshoot_fraction",
                    context,
                    "head158:predictable_stop",
                    panel,
                    components,
                    reference,
                    resource,
                    workload,
                    diagnostic=True,
                    comparison="actual_whole_child_vs_predeclared_CPU_threshold",
                    estimand="negative_six_family_mean_positive_atomic_overshoot_fraction",
                )
            )
    return events, diagnostics


def fit_events(summary, reference):
    if summary["schema"] != "origin158_fit_summary/v1" or summary["completed"] != 207:
        raise ContractError("full-network207-fit contract incomplete")
    index = index_unique(summary["records"], ("lane", "seed", "label"))
    if len(index) != 207 or {r["label"] for r in summary["records"]} != {"F", "M", "J"}:
        raise ContractError("full-network label roster changed")
    pair_index = index_unique(summary["comparisons"], ("lane", "seed", "comparison"))
    if len(pair_index) != 138:
        raise ContractError("full-network paired comparison count changed")
    events, diagnostics = [], {}
    for label in ("J", "M"):
        rows = [r for r in summary["comparisons"] if r["comparison"] == label + "/F"]
        for row in rows:
            f = index[(row["lane"], row["seed"], "F")]
            c = index[(row["lane"], row["seed"], label)]
            if f["initial_model_sha256"] != c["initial_model_sha256"]:
                raise ContractError(
                    "paired full-network fits have different initialization bytes"
                )
            if (
                row["baseline_component"] != f["fit_receipt"]
                or row["candidate_component"] != c["fit_receipt"]
            ):
                raise ContractError("shared-F fit component identity mismatch")
            if (
                row["baseline_model_sha256"] != f["model_sha256"]
                or row["candidate_model_sha256"] != c["model_sha256"]
            ):
                raise ContractError("paired full-network model identity mismatch")
            baseline = finite(f["heldout_reference"]["test"]["loss"], "F test loss")
            candidate = finite(
                c["heldout_reference"]["test"]["loss"], "candidate test loss"
            )
            if baseline <= 0:
                raise ContractError(
                    "relative full-network loss has no positive denominator"
                )
            same_number(row["baseline_test_loss"], baseline, "paired F test loss")
            same_number(
                row["candidate_test_loss"], candidate, "paired candidate test loss"
            )
            same_number(
                row["relative_test_loss_reduction"],
                (baseline - candidate) / baseline,
                "relative full-network loss reduction",
            )
            alias = f["model_sha256"] == c["model_sha256"]
            if row["nullalias"] != alias:
                raise ContractError(
                    "full-network model-byte alias classification changed"
                )
            if alias:
                same_number(
                    baseline, candidate, "identical-model heldout loss", tolerance=1e-12
                )
        panel = family_macro(rows, lambda r: r["relative_test_loss_reduction"])
        components = []
        for row in rows:
            key = f"{row['lane']}/{row['seed']}"
            components.extend(
                [
                    atom(row["baseline_component"], "F_fullnetwork_fit", key + "/F"),
                    atom(
                        row["candidate_component"],
                        label + "_fullnetwork_fit",
                        key + "/" + label,
                    ),
                ]
            )
        consumer = (
            "engine158:J_vs_F_learning"
            if label == "J"
            else "engine158:M_vs_F_learning_diagnostic"
        )
        workload = {
            "lanes": 23,
            "families": 6,
            "seeds": sorted(EXPECTED_SEEDS),
            "train_rows_per_lane": 32,
            "test_rows_per_lane": 8,
            "shared_baseline": "engine158/fullnetwork/F/final48",
            "plan_sha256": summary["plan_sha256"],
            "alias_rule": "all69 paired fits retained; identical-model losses contribute their actual zero",
        }
        events.append(
            make_event(
                "engine/fullnetwork/" + label + "_vs_F/test_relative_loss",
                "learning",
                "dimensionless_relative_test_loss_reduction",
                "fullnetwork48_test",
                consumer,
                panel,
                components,
                reference,
                {
                    "updates": 48,
                    "optimizer": "SGD",
                    "learning_rate": 0.08,
                    "selection": "fixed final48; calibration-only J coefficient",
                },
                workload,
                comparison=label + "/F",
                estimand="six_family_macro_relative_test_loss_reduction",
                eligibility={"all_required_families": panel["family_count"] == 6},
            )
        )
        diagnostics[label + "/F"] = {
            "paired_fits": len(rows),
            "model_byte_aliases": sum(r["nullalias"] for r in rows),
            "panel": panel,
        }
    diagnostics["fit_costs"] = {
        "fit_only_cpu_ns": sum(int(r["fit_only_cpu_ns"]) for r in summary["records"]),
        "scope": "nested fit clocks; not added to encompassing engine invocation costs",
        "shared_acquisition_selector_export_costs": "retained in independent outer receipts",
    }
    return events, diagnostics


def root_events(summary, reference):
    if summary["schema"] != "origin158_root_summary/v1":
        raise ContractError("root diagnostic schema changed")
    if (
        summary["completed_reference_roots"] != 184
        or summary["completed_consumer_records"] != 1656
    ):
        raise ContractError("root reference/consumer coverage incomplete")
    if summary["primary_horizon"] != 3 or not summary["all3_horizons_paid"]:
        raise ContractError("root horizon or paid-warmup contract changed")
    index = index_unique(summary["records"], ("lane", "seed", "root_id", "consumer"))
    if len(index) != 1656:
        raise ContractError("root consumer rows duplicated")
    if {r["consumer"] for r in summary["records"]} != {
        "F_model/fresh",
        "F_model/memory",
        "J_model/fresh",
    }:
        raise ContractError("root consumer roster changed")
    references = index_unique(summary["references"], ("lane", "root_id"))
    events, diagnostics = [], {}
    for label in ("J_model/fresh", "F_model/memory"):
        pairs = []
        components = []
        for row in summary["records"]:
            if row["consumer"] != label:
                continue
            key = (row["lane"], row["seed"], row["root_id"], "F_model/fresh")
            baseline = index[key]
            for current in (row, baseline):
                if current["primary_horizon"] != 3 or current["paid_horizons"] != 3:
                    raise ContractError("individual root paid-horizon contract changed")
                answers = {x["horizon"]: x for x in current["answers"]}
                if set(answers) != {1, 2, 3}:
                    raise ContractError("root answers do not contain all paid horizons")
                same_number(
                    answers[3]["proxy_regret"],
                    current["primary_proxy_regret"],
                    "root primary horizon value",
                )
            same_model = row["model"]["sha256"] == baseline["model"]["sha256"]
            alias = label == "J_model/fresh" and same_model
            if label == "F_model/memory" and not same_model:
                raise ContractError(
                    "memory search diagnostic must share F evaluator bytes"
                )
            pairs.append(
                {
                    "lane": row["lane"],
                    "family": row["family"],
                    "seed": row["seed"],
                    "root_id": row["root_id"],
                    "gain": baseline["primary_proxy_regret"]
                    - row["primary_proxy_regret"],
                    "nullalias": alias,
                    "baseline_regret": baseline["primary_proxy_regret"],
                    "candidate_regret": row["primary_proxy_regret"],
                }
            )
            name = f"{row['lane']}/{row['seed']}/{row['root_id']}"
            components.extend(
                [
                    atom(baseline["artifact"], "F_root_diagnostic", name + "/F"),
                    atom(
                        row["artifact"], "candidate_root_diagnostic", name + "/" + label
                    ),
                    atom(
                        references[(row["lane"], row["root_id"])]["artifact"],
                        "named512_reference",
                        row["lane"] + "/" + row["root_id"] + "/reference",
                    ),
                ]
            )
        if len(pairs) != 552:
            raise ContractError("root comparison must have23*3*8 paired roots")
        all_panel = family_macro(pairs, lambda r: r["gain"])
        nonalias = [r for r in pairs if not r["nullalias"]]
        panel = (
            family_macro(
                nonalias, lambda r: r["gain"], require_full=False, require_seeds=False
            )
            if nonalias
            else None
        )
        consumer = (
            "engine158:J_vs_F_root"
            if label == "J_model/fresh"
            else "engine158:memory_root_diagnostic"
        )
        diagnostics[label] = {
            "all_paired_panel": all_panel,
            "nonnull_panel": panel,
            "paired_roots": len(pairs),
            "nullalias_roots": len(pairs) - len(nonalias),
            "nullalias_rows": [r for r in pairs if r["nullalias"]],
            "true_score_error_bound": None,
        }
        events.append(
            make_event(
                "engine/root/" + label + "_vs_F_fresh/horizon3",
                "root_proxy",
                "dimensionless_named512_reference_proxy_regret",
                "named512_horizon3",
                consumer,
                panel,
                components,
                reference,
                {
                    "nominal_move_cpu": 16,
                    "primary_horizon": 3,
                    "all_paid_horizons": 3,
                    "reference_logical_limit": 512,
                    "true_score_error_bound": None,
                },
                {
                    "shared_baseline": "engine158/F_model_fresh/test_roots",
                    "lanes": 23,
                    "families": 6,
                    "plan_sha256": summary["plan_sha256"],
                    "conditioning": "nonnull changed-model J/F pairs; byte-alias clock variation retained separately",
                },
                diagnostic=panel is None,
                comparison=label + "/F_model/fresh",
                estimand="six_family_macro_named512_proxy_regret_reduction_on_nonalias_pairs",
                eligibility={
                    "all_required_families": panel is not None
                    and panel["family_count"] == 6,
                    "nonnull_outcomes": len(nonalias),
                },
            )
        )
    return events, diagnostics


def completion_panel(rows):
    """Bounds on unassigned outcomes in the declared finite nonalias panel."""
    if not rows:
        return None
    points = []
    for row in rows:
        outcome = row["candidate_outcome"]
        if outcome is not None and (
            type(outcome) not in (int, float) or outcome not in (-1, 0, 1)
        ):
            raise ContractError("invalid signed terminal utility")
        status = str(row["status"]).lower()
        if outcome is not None and any(
            word in status for word in ("censor", "error", "fail", "void")
        ):
            raise ContractError("undefined native endpoint was given a WDL")
        points.append(
            {
                "lane": row["lane"],
                "family": row["family"],
                "seed": row["seed"],
                "point": float(outcome) if outcome is not None else 0.0,
                "lower": float(outcome) if outcome is not None else -1.0,
                "upper": float(outcome) if outcome is not None else 1.0,
            }
        )
    panel = family_macro(
        points, lambda r: r["point"], require_full=False, require_seeds=False
    )
    lower = family_macro(
        points, lambda r: r["lower"], require_full=False, require_seeds=False
    )
    upper = family_macro(
        points, lambda r: r["upper"], require_full=False, require_seeds=False
    )
    panel.update(
        lower=lower["gain"],
        upper=upper["gain"],
        bounds_kind="finite_completion_range",
        midpoint_convention="unknown utilities represented by interval midpoint only",
        lower_family_values=lower["family_values"],
        upper_family_values=upper["family_values"],
        unknown_outcomes=sum(r["candidate_outcome"] is None for r in rows),
        known_outcomes=sum(r["candidate_outcome"] is not None for r in rows),
        confidence_interval=False,
        cycle_voids_remain_void=True,
    )
    return panel


def native_events(summary, reference):
    if (
        summary["schema"] != "origin158_native_game_summary/v1"
        or summary["completed"] != 552
    ):
        raise ContractError("native552-attempt summary incomplete")
    index_unique(summary["records"], ("id",))
    events, diagnostics = [], {}
    for contrast in ("search", "transfer"):
        all_rows = [r for r in summary["records"] if r["contrast"] == contrast]
        if len(all_rows) != 276:
            raise ContractError("native contrast must contain276 attempts")
        index_unique(all_rows, ("lane", "seed", "opening_index", "candidate_player"))
        family_macro(all_rows, lambda row: 0.0)
        eligible = []
        for row in all_rows:
            if row["opening_index"] not in (0, 1) or row["candidate_player"] not in (
                -1,
                1,
            ):
                raise ContractError("native opening/color roster changed")
            identities = row["model_identities"]
            if set(identities) != {"1", "-1"}:
                raise ContractError("native game model identity pair missing")
            same_model = identities["1"]["sha256"] == identities["-1"]["sha256"]
            if contrast == "search" and not same_model:
                raise ContractError("native search contrast changed evaluator bytes")
            if contrast == "transfer" and row["nullalias"] != same_model:
                raise ContractError("native transfer byte-alias classification changed")
            if row["strength_credit_eligible"] == row["nullalias"]:
                raise ContractError("native null-alias eligibility inconsistent")
            if contrast == "search" and row["nullalias"]:
                raise ContractError("same-model search control incorrectly excluded")
            if row["strength_credit_eligible"]:
                eligible.append(row)
        panel = completion_panel(eligible)
        voids = sum(
            "void" in str(r["status"]).lower()
            or "cycle" in str(r["stop_reason"]).lower()
            for r in eligible
            if r["candidate_outcome"] is None
        )
        components = [atom(r["artifact"], "native_game", r["id"]) for r in all_rows]
        consumer = (
            "engine158:J_vs_F_transfer"
            if contrast == "transfer"
            else "engine158:memory_search_diagnostic"
        )
        diagnostics[contrast] = {
            "attempts": len(all_rows),
            "nonnull_attempts": len(eligible),
            "nullalias_attempts": len(all_rows) - len(eligible),
            "statuses": dict(sorted(Counter(r["status"] for r in all_rows).items())),
            "unknown_by_stop_reason": dict(
                sorted(
                    Counter(
                        r["stop_reason"]
                        for r in eligible
                        if r["candidate_outcome"] is None
                    ).items()
                )
            ),
            "typed_cycle_voids": voids,
            "panel": panel,
        }
        events.append(
            make_event(
                "engine/native/" + contrast,
                "strength",
                "signed_terminal_utility",
                "native_transfer"
                if contrast == "transfer"
                else "native_search_diagnostic",
                consumer,
                panel,
                components,
                reference,
                {
                    "nominal_move_cpu": 16,
                    "whole_game_cpu_ns": 10_000_000_000,
                    "wall_seconds": 60,
                    "fixed_family_ply_caps": True,
                },
                {
                    "shared_baseline": "engine158/native/common_F",
                    "lanes": 23,
                    "families": 6,
                    "seeds": sorted(EXPECTED_SEEDS),
                    "opening_count_per_lane": 2,
                    "both_colors": True,
                    "conditioning": "nonalias transfer attempts; same-model search attempts retained",
                },
                diagnostic=panel is None,
                comparison="J/F_under_common_fresh"
                if contrast == "transfer"
                else "memory/fresh_under_same_F",
                estimand="nonalias_finite_panel_signed_terminal_utility",
                eligibility={
                    "all_required_families": panel is not None
                    and panel["family_count"] == 6,
                    "nonnull_outcomes": len(eligible),
                    "undefined_cycle_voids": voids,
                },
            )
        )
    return events, diagnostics


def external_events(summary, reference):
    if (
        summary["schema"] != "origin158_external_summary/v1"
        or summary["executed"] != 76
        or not summary["complete"]
    ):
        raise ContractError("external76-attempt diagnostic incomplete")
    rows = summary["receipts"]
    index_unique(rows, ("path",))
    if len(rows) != 76:
        raise ContractError("external receipt count mismatch")
    components = [
        atom(
            {"path": r["path"], "sha256": r["sha256"]},
            "external_game",
            str(r["cell"]["id"]),
        )
        for r in rows
    ]
    event = make_event(
        "engine/external/F_J_diagnostics",
        "strength",
        "expected_score_difference",
        "external_diagnostic",
        "engine158:external_diagnostic",
        None,
        components,
        reference,
        {
            "compute": "measured classes retained; oracle and unmatched routes remain diagnostics"
        },
        {
            "shared_baseline": "engine158/external/F",
            "planned_attempts": 76,
            "routes": 8,
        },
        diagnostic=True,
        comparison="F/J_against_declared_external_routes",
        estimand="diagnostic_only_no_matched_strength_reward",
    )
    return [event], {
        "totals": summary["totals"],
        "by_student": summary["by_student"],
        "by_route": summary["by_route"],
        "blocked_lanes": summary["blocked_lanes"],
        "nullalias_attempts": sum(r["nullalias"] for r in rows),
        "compute_classes": dict(
            sorted(Counter(r["compute158"]["classification"] for r in rows).items())
        ),
        "performance_credit": 0,
    }


def check_model_links(fits, roots, games, external):
    """Bind the evaluators in deployment summaries to the actual new fit records."""
    index = index_unique(fits["records"], ("lane", "seed", "label"))
    for row in roots["records"]:
        label = "J" if row["consumer"] == "J_model/fresh" else "F"
        fit = index[(row["lane"], row["seed"], label)]
        if (
            row["model"]["sha256"] != fit["model_sha256"]
            or row["fit_receipt"] != fit["fit_receipt"]
        ):
            raise ContractError("root evaluator does not match its actual158 fit")
    for row in games["records"]:
        for player, identity in row["model_identities"].items():
            label = (
                "J"
                if row["contrast"] == "transfer"
                and int(player) == row["candidate_player"]
                else "F"
            )
            if (
                identity["sha256"]
                != index[(row["lane"], row["seed"], label)]["model_sha256"]
            ):
                raise ContractError(
                    "native game evaluator does not match its actual158 fit"
                )
    for row in external["receipts"]:
        lane = row["cell"]["lane"]
        for label in ("F", "J"):
            if (
                row["paired_student_models"][label]["sha256"]
                != index[(lane, 1585101, label)]["model_sha256"]
            ):
                raise ContractError(
                    "external paired evaluator does not match its actual158 fit"
                )


def build_analysis(api):
    d, run = Path(api.D), Path(api.RUN)
    engine_ref = file_record(d / "ENGINE_ANALYSIS_INPUTS158.json")
    head_ref = file_record(d / "HEAD_ANALYSIS158.json")
    engine = read(engine_ref["path"])
    head = read(head_ref["path"])
    if (
        engine["schema"] != "origin158_engine_analysis_inputs/v1"
        or engine["missing_summaries"]
    ):
        raise ContractError("engine analysis inputs are incomplete")
    expected = {"fits", "mixtures", "roots", "native_games", "external"}
    if set(engine["summaries"]) != expected:
        raise ContractError("engine summary roster changed")
    sources = [
        engine_ref,
        head_ref,
        engine["engine_plan"],
        engine["engine_inputs"],
        engine["engine_contract"],
        engine["binary"],
    ]
    sources += [
        {"path": path, "sha256": value} for path, value in engine["sources"].items()
    ]
    sources += list(engine["summaries"].values()) + list(engine["invocation_receipts"])
    sources += [
        head[k]
        for k in ("plan", "input_manifest", "fixed_timing", "cpu_timing", "budgets")
    ]
    head_plan = read(head["plan"]["path"])
    sources += [head_plan["contract"], head_plan["binary"]]
    sources += [
        {"path": str(d / name), "sha256": value}
        for name, value in head_plan["sources"].items()
    ]
    sources += [
        row[label + "_receipt"]
        for comparison in head["comparisons"]
        for row in comparison["paired_rows"]
        for label in ("candidate", "baseline")
    ]
    verify_sources(sources)
    summaries = {name: read(ref["path"]) for name, ref in engine["summaries"].items()}
    if summaries["mixtures"]["completed"] != 23:
        raise ContractError("calibration mixture23-lane contract incomplete")
    for name in ("fits", "mixtures", "roots", "native_games"):
        if summaries[name]["plan_sha256"] != engine["engine_plan"]["sha256"]:
            raise ContractError("engine summary uses a different frozen plan")
    check_model_links(
        summaries["fits"],
        summaries["roots"],
        summaries["native_games"],
        summaries["external"],
    )
    events, diagnostics = [], {}
    for name, builder, payload, ref in (
        ("head", head_events, head, head_ref),
        ("fits", fit_events, summaries["fits"], engine["summaries"]["fits"]),
        ("roots", root_events, summaries["roots"], engine["summaries"]["roots"]),
        (
            "native",
            native_events,
            summaries["native_games"],
            engine["summaries"]["native_games"],
        ),
        (
            "external",
            external_events,
            summaries["external"],
            engine["summaries"]["external"],
        ),
    ):
        new_events, diagnostic = builder(payload, ref)
        if name != "head":
            for event in new_events:
                event["resource_contract"].update(
                    {
                        "frozen_engine_contract_sha256": engine["engine_contract"][
                            "sha256"
                        ],
                        "engine_plan_sha256": engine["engine_plan"]["sha256"],
                    }
                )
                event["workload_contract"]["engine_inputs_sha256"] = engine[
                    "engine_inputs"
                ]["sha256"]
        events.extend(new_events)
        diagnostics[name] = diagnostic
    from command_snapshot158 import load_science_command_snapshot

    command_snapshot = load_science_command_snapshot(
        api, expected_engine_plan=engine["engine_plan"]
    )
    complete_commands = command_snapshot["commands"]
    sources.extend(command_snapshot["source_records"])
    from head_deploy_adapter158 import deployed_root_events, named_reference_group

    deployed_ref = file_record(run / "head_deploy158/SUMMARY158.json")
    deployed_events, deployed_diagnostics, deployed_sources = deployed_root_events(
        read(deployed_ref["path"]),
        deployed_ref,
        head,
        head_ref,
        summaries["roots"],
        engine,
        d,
        complete_commands,
    )
    sources.extend(deployed_sources)
    verify_sources(deployed_sources)
    for event in events:
        if event["context"] == "named512_horizon3":
            event["workload_contract"]["shared_named512_reference_group"] = (
                named_reference_group(summaries["roots"])
            )
    events.extend(deployed_events)
    diagnostics["head_deployment"] = deployed_diagnostics
    invocations = [read(ref["path"]) for ref in engine["invocation_receipts"]]
    for row in invocations:
        if row["schema"] != "origin158_outer_invocation/v1":
            raise ContractError("engine outer-cost receipt schema changed")
        if (
            row["allin_cpu_ns"]
            != row["runner_process_cpu_ns"] + row["child_process_cpu_ns"]
        ):
            raise ContractError("engine whole CPU decomposition inconsistent")
    timings = {name: read(head[name + "_timing"]["path"]) for name in ("fixed", "cpu")}
    costs = {
        "engine_outer_invocations": len(invocations),
        "engine_outer_allin_cpu_ns": sum(row["allin_cpu_ns"] for row in invocations),
        "engine_outer_statuses": dict(
            sorted(Counter(row["status"] for row in invocations).items())
        ),
        "all_completed_command_receipts": len(complete_commands),
        "all_completed_command_cpu_ns": sum(
            row["complete_cpu_ns"] for _, row in complete_commands
        ),
        "completed_command_statuses": dict(
            sorted(
                Counter(str(row["exit_code"]) for _, row in complete_commands).items()
            )
        ),
        "scientific_command_snapshot": command_snapshot["snapshot"],
        "scientific_command_cutoff": command_snapshot["cutoff"],
        "complete_command_scope": "immutable pre-C08 scientific receipt snapshot; imports, setup, serialization, waited descendants and launcher CPU once; failed/repeated attempts retained; later harness/review/restore costs separate",
        "head_deployment_complete_command_subset": deployed_diagnostics[
            "complete_command_costs"
        ],
        "inner_engine_phase_and_head_timing_subsets_not_added_to_complete_commands": True,
        "head_runner_and_child_cpu_seconds": {
            name: value["whole_runner_and_child_cpu_seconds"]
            for name, value in timings.items()
        },
        "head_analysis_cpu_seconds": head["analysis_cpu_seconds"],
        "fit_only_and_search_timers_not_added": True,
        "head_comparison_scope": "prepared-input whole child; shared acquisition/export retained separately",
        "scope": "declared outer scopes retained; no fabricated grand total across nested timers",
    }
    return {
        "schema": "origin158_canonical_analysis/v1",
        "events": sorted(events, key=lambda e: e["key"]),
        "source_records": sorted(
            {canonical(x): x for x in sources}.values(), key=canonical
        ),
        "adapter_source": file_record(Path(__file__)),
        "diagnostics": diagnostics,
        "paid_cost_boundaries": costs,
        "inherited157_new_observations": 0,
        "unit_and_resource_contracts_separate": True,
        "statistical_confidence_claim": False,
        "original_P2_promoted": False,
    }
