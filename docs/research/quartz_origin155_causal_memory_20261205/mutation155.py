#!/usr/bin/env python3
"""Read-only Origin155 component mutation and completed-data diagnostics.

This module does not import research155, invoke a search, fit a model, alter a
gate, or update a harness weight. Inputs are hashed and read; the only writes
are the two explicitly requested report files. ``prepare`` reports pending
empirical evidence. ``analyze`` requires complete manifests and P ledgers.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


SCHEMA = "origin155_contextual_mutation_diagnostics/v1"
PAYLOAD_SCHEMA = "origin155_context_payload_resolution/v1"
FEATURES = (
    "action_dimension",
    "logical_resource",
    "physical_resource",
    "cpu_threshold",
    "exact_root_candidate",
    "compatible_prefix_count",
    "compatible_payload_bytes",
    "origin_epoch_fraction",
    "lookup_burden",
    "historical_root_forward_cpu",
    "fast_trace",
    "slow_trace",
)

# These are component-level mutations. A consumer being implemented does not
# imply that every historical algorithm assigned to that route was executed.
ROUTES = {
    "audit": (
        "reserve",
        [],
        "Retain missed-opportunity samples and recorded inclusion probabilities; add a paid rejected-node audit only in a separately frozen experiment.",
        "The deterministic revival ordinal is not an inclusion probability or an IPW experiment.",
    ),
    "control": (
        "selected_control_component",
        ["paid_native_controls"],
        "Retain matched state/model/resource controls; compare paid-Z, blind-C and full-G with complete lifecycle receipts.",
        "Logical state matching does not equate hardware state, timing traces or policy-induced future stores.",
    ),
    "cost_gate": (
        "selected_causal_gate_component",
        ["causal_native_gate"],
        "Move the predecision observation and fixed gate into the paid native call; diagnose pair score sensitivity before proposing additional features.",
        "Header-first gating is inherited. Inner score threshold is zero after observation cost is sunk; full pipeline cost still includes that observation.",
    ),
    "demand": (
        "selected_exact_memory_component",
        ["causal_native_gate"],
        "Preserve owned first-touch evaluator results, exact identity checks and fresh search statistics; expose only borrowed predecision metadata to the controller.",
        "Reused evaluator output is not copied empirical visits or proof that a whole structurally pruned branch was resurrected.",
    ),
    "entropy": (
        "reserve",
        [],
        "Retain an information statistic as an explicitly paid candidate feature, to be tested against the frozen causal header in a future experiment.",
        "Information, entropy and synchronization do not themselves prove decision benefit or literal thermodynamic savings.",
    ),
    "identity": (
        "selected_identity_component",
        ["causal_native_gate", "deterministic_revival"],
        "Keep evaluator bytes/history/rule identity separate from mutable controller ordinal; permit a read-only header without creating resident identities.",
        "No board-only, index-only or hash-only equality; stale epochs still require current evaluation.",
    ),
    "incremental": (
        "reserve",
        [],
        "Use measured header lookup burden to specify a future exact metadata index, charging index updates and proving no missed compatible records.",
        "The present header scan is not an implemented sparse dependency index.",
    ),
    "learning": (
        "selected_guarded_learning_component",
        ["guarded_P"],
        "Retain decision-aware gradients, then diagnose their orthogonal energy and the independent true hinge right derivative under the frozen P correction.",
        "Local observed loss protection is relative to current P after its base SGD step, not final domination of independently evolved G or playing strength.",
    ),
    "model": (
        "reserve",
        [],
        "Preserve the evaluator or plastic-state idea as a separately typed model/epoch proposal, with its own actual training and paid inference study.",
        "No CTM/CMM/SNN implementation or cognitive equivalence follows from a small tanh gate or dual trace.",
    ),
    "proof": (
        "reserve",
        [],
        "Retain exact rule/proof obligations separately from evaluator memory; a future merge requires explicit obligation identity and proof verification.",
        "An unfinished proof or neural estimate is not an exact value; evidence cannot be imported as duplicate visits.",
    ),
    "receipt": (
        "selected_accounting_component",
        ["paid_native_controls"],
        "Preserve CPU threshold, nonpreemptible quantum, acquisition and whole-cell cost receipts while keeping logical and physical work distinct.",
        "Saved forwards do not guarantee lower all-in CPU; acquisition and coordinator CPU must not be counted twice.",
    ),
    "retention": (
        "selected_revival_component_with_retention_reserve",
        ["deterministic_revival"],
        "Add an explicit paid ordinal revival opportunity to a cold bypassing controller, retaining the existing exact store and its cap; adaptive retention remains a reserve.",
        "The period-16 opportunity guarantee applies to a contiguous active eligible G/C block. Interleaved controls or terminal calls may consume due ordinals.",
    ),
    "risk": (
        "selected_point_predictor_with_risk_reserve",
        ["causal_native_gate"],
        "Use observed F/M predecision pair differences to diagnose fixed score margins; retain calibrated uncertainty or risk spending as a separate future component.",
        "A point predictor and an exact-real input Lipschitz bound are neither a prediction-error interval nor an empirical strength certificate.",
    ),
    "runtime": (
        "selected_fused_call_with_runtime_reserve",
        ["causal_native_gate"],
        "Retain one paid native call and one evaluator load; keep asynchronous scheduling or batching ideas as independently costed reserve mutations.",
        "Fusing a call does not make reading the header physically neutral or prove an end-to-end speedup.",
    ),
    "symmetry": (
        "identity_guard_selected_transform_reserve",
        ["paid_native_controls"],
        "Preserve typed action/history consistency and split provenance; reuse an actual symmetry transport only after its rule/history obligations are verified.",
        "Fresh key exclusions do not prove disjointness of every symmetry orbit or trajectory component.",
    ),
    "transaction": (
        "selected_failure_preservation_component",
        ["paid_native_controls"],
        "Preserve exact source and outcome bytes, failed contexts and fallback receipts while introducing the new consumer in its own context.",
        "A missing, crashed or censored run never becomes a loss, draw or successful rerun.",
    ),
}

EXPLICIT_ROUTES = {
    "N153-C01": "demand",
    "N153-C02": "cost_gate",
    "N153-C03": "cost_gate",
    "N153-C04": "demand",
    "N153-C05": "identity",
    "N153-C06": "retention",
    "N153-C07": "retention",
    "N153-C08": "model",
    "N153-C09": "learning",
    "N153-C10": "retention",
    "N153-R01": "retention",
    "N153-R02": "demand",
    "N153-R03": "control",
    "N153-R04": "receipt",
    "N153-R05": "risk",
    "N153-R06": "audit",
    "N153-R07": "incremental",
    "N153-R08": "receipt",
    "N153-R09": "retention",
    "N153-R10": "model",
    "N154-C01": "control",
    "N154-C02": "learning",
    "N154-C03": "learning",
    "N154-C04": "runtime",
    "N154-C05": "identity",
    "N154-C06": "risk",
    "N154-C07": "learning",
    "N154-C08": "cost_gate",
    "N154-C09": "model",
    "N154-C10": "cost_gate",
    "N154-R01": "receipt",
    "N154-R02": "retention",
    "N154-R03": "receipt",
    "N154-R04": "learning",
    "N154-R05": "cost_gate",
    "N154-R06": "risk",
    "N154-R07": "receipt",
    "N154-R08": "control",
    "N154-R09": "learning",
    "N154-R10": "retention",
}


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_input(path):
    path = Path(path).resolve()
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("input changed during read: " + str(path))
    obj = json.loads(raw)
    return obj, {"path": str(path), "sha256": digest(raw), "bytes": len(raw)}


def finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def scalar_stats(values):
    values = list(values)
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    if not all(finite(x) for x in values):
        raise ValueError("nonfinite diagnostic scalar")
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def pointer_escape(value):
    return str(value).replace("~", "~0").replace("/", "~1")


def hash_references(value, payloads, pointer=""):
    """Retain every actual keyed reference and its exact location, not an ID guess."""
    result = []
    if isinstance(value, dict):
        for key, item in value.items():
            result.extend(
                hash_references(item, payloads, pointer + "/" + pointer_escape(key))
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            result.extend(hash_references(item, payloads, pointer + "/" + str(index)))
    elif isinstance(value, str) and value in payloads:
        result.append({"payload_sha256": value, "reference_pointer": pointer})
    return result


def payload_identity(key, value):
    if digest(canonical(value)) == key:
        convention = "canonical_json_value"
    elif (
        isinstance(value, dict)
        and isinstance(value.get("source_segment"), str)
        and digest(canonical(value["source_segment"])) == key
    ):
        convention = "canonical_json_exact_AST_source_segment"
    else:
        raise ValueError("retained payload identity mismatch: " + key)
    if isinstance(value, dict) and "source_segment" in value:
        kind = "exact_AST_source_segment"
    elif isinstance(value, dict):
        kind = "structured_registry_payload"
    elif isinstance(value, str):
        kind = "literal_text_payload"
    elif isinstance(value, (float, int)) and not isinstance(value, bool):
        kind = "registry_numeric_literal_only"
    else:
        kind = "other_literal_" + type(value).__name__
    return {
        "payload_sha256": key,
        "identity_convention": convention,
        "kind": kind,
        "json_type": type(value).__name__,
        "complete_executable_original_algorithm_verified": False,
        "algorithm_payload_note": "Registry/source text or numeric literal is retained; executable original algorithm completeness is not asserted.",
    }


def build_context_catalog(registry_path, payload_library_path, expected=1051):
    registry, registry_id = read_input(registry_path)
    library, library_id = read_input(payload_library_path)
    records = registry.get("records")
    if (
        not isinstance(records, list)
        or len(records) != expected
        or registry.get("record_count") != expected
    ):
        raise ValueError("wrong retained context population")
    payloads = library["source_payloads"]
    identities = {key: payload_identity(key, value) for key, value in payloads.items()}
    entries, used, ids = [], set(), set()
    route_counts, resolution_counts, payload_kind_context_counts = (
        Counter(),
        Counter(),
        Counter(),
    )
    for index, wrapper in enumerate(records):
        context = wrapper["context_id"]
        if context in ids:
            raise ValueError("context identity collision: " + context)
        ids.add(context)
        record = wrapper["record"]
        inherited = record.get("component_reuse", {})
        candidate = record.get("candidate_id", record.get("id"))
        route = inherited.get("route_id")
        basis = "inherited_explicit_component_reuse_route"
        if route is None:
            if (
                not context.startswith(("origin153:", "origin154:"))
                or candidate not in EXPLICIT_ROUTES
            ):
                raise ValueError("unmapped contextual mechanism: " + context)
            route, basis = (
                EXPLICIT_ROUTES[candidate],
                "explicit_context_scoped_153_154_mechanism_map",
            )
        if route not in ROUTES:
            raise ValueError("unknown typed reuse route: " + str(route))
        disposition, consumers, proposal, guard = ROUTES[route]
        refs = hash_references(record, payloads)
        keys = sorted({r["payload_sha256"] for r in refs})
        used.update(keys)
        missing_declared = []
        declared = record.get("source_payload_ref")
        if isinstance(declared, str) and declared not in payloads:
            missing_declared.append(declared)
        if keys:
            kinds = {identities[k]["kind"] for k in keys}
            resolution = (
                "retained_numeric_literals_only_no_algorithm_payload"
                if kinds == {"registry_numeric_literal_only"}
                else "retained_payload_reference_resolved"
            )
        elif context.startswith(("origin153:", "origin154:")):
            kinds = {"embedded_final_harness_candidate_record"}
            resolution = "embedded_final_candidate_only_no_separate_payload_reference"
        else:
            kinds = {"unresolved_payload"}
            resolution = "no_resolvable_retained_payload_reference"
        if missing_declared:
            resolution = "declared_payload_reference_missing"
        source = {
            "registry": registry_id,
            "json_pointer": f"/records/{index}",
            "wrapper_canonical_sha256": digest(canonical(wrapper)),
            "record_canonical_sha256": digest(canonical(record)),
            "inherited_source_sha256": wrapper.get("source_sha256"),
            "canonical_context_id": record.get("canonical_context_id"),
            "provenance": record.get("provenance"),
        }
        # Each original record remains accessible exactly through the hashed
        # registry and JSON pointer. Copy its status/failure objects verbatim.
        preserved = {
            key: record[key]
            for key in (
                "source_status",
                "whole_candidate",
                "research_prior",
                "status",
                "route",
                "failure_guard",
                "assumptions",
                "limitations",
                "log_priority",
                "proposal_weight",
                "prior_status",
            )
            if key in record
        }
        entry = {
            "context_id": context,
            "candidate_id": candidate,
            "name": record.get("name"),
            "source": source,
            "original_status_failure_and_prior_fields": preserved,
            "payload_resolution": {
                "schema": PAYLOAD_SCHEMA,
                "status": resolution,
                "library": library_id,
                "references": refs,
                "resolved": [identities[k] for k in keys],
                "missing_declared_references": missing_declared,
                "complete_algorithm_availability": "not_established_by_retained_registry_payloads",
            },
            "component_mutation": {
                "route": route,
                "classification_basis": basis,
                "historical_component": inherited.get("component", record.get("name")),
                "historical_failure_guard": inherited.get("failure_guard"),
                "disposition": disposition,
                "proposed_155_consumers": consumers,
                "operation": proposal,
                "context_specific_guard": guard,
                "scope": "Only the named transferable component is selected/proposed; no whole historical algorithm execution is implied.",
                "proposal_status": "component_design_hypothesis_not_individual_outcome",
            },
            "whole_candidate_rerun": False,
            "new_performance_credit": False,
            "historical_failure_status_upgraded": False,
        }
        entries.append(entry)
        route_counts[route] += 1
        resolution_counts[resolution] += 1
        payload_kind_context_counts.update(kinds)
    if registry.get("all_whole_candidates_rerun") is not False:
        raise ValueError("registry unexpectedly claims whole reruns")
    return {
        "schema": "origin155_context_component_catalog/v1",
        "registry": registry_id,
        "payload_library": library_id,
        "contexts": len(entries),
        "payload_library_objects": len(payloads),
        "payload_objects_referenced": len(used),
        "payload_objects_unreferenced": sorted(set(payloads) - used),
        "payload_identity_counts": dict(
            Counter(x["identity_convention"] for x in identities.values())
        ),
        "payload_kind_counts": dict(Counter(x["kind"] for x in identities.values())),
        "context_payload_status_counts": dict(resolution_counts),
        "context_payload_kind_counts_nonexclusive": dict(payload_kind_context_counts),
        "route_counts": dict(sorted(route_counts.items())),
        "historical_source_registry": library.get("historical_registry_sources", []),
        "inherited_route_catalog": library.get("route_catalog", {}),
        "population_is_independent_trials": False,
        "all_whole_candidates_rerun": False,
        "source_status_and_failure_preservation": "Exact original wrapper/record is retained by registry hash and pointer; status/failure fields are also copied without upgrades.",
        "entries": entries,
    }


def geometry(a, b, c, gamma):
    """Exact-real algebra evaluated in float64 for recorded gradient scalars.

    The selected hinge gradient need not equal the nonsmooth right derivative.
    Floating evaluation is diagnostic; no directed-rounding enclosure is used.
    """
    if not all(finite(x) for x in (a, b, c, gamma)) or a < 0 or b < 0 or gamma < 0:
        raise ValueError("invalid gradient geometry scalars")
    tolerance = 1e-11 * max(1.0, a * b, c * c)
    if c * c > a * b + tolerance:
        raise ValueError("gradient scalars violate Cauchy-Schwarz")
    if a == 0:
        if abs(c) > 1e-12:
            raise ValueError("nonzero cross term with zero base gradient")
        return {
            "available": False,
            "reason": "zero_base_head_gradient",
            "a_norm2": a,
            "b_norm2": b,
            "c_inner_product": c,
            "gamma": gamma,
        }
    beta = max(0.0, gamma - c / a)
    base_slope = -c - beta * a
    hinge_energy = b + beta * c
    perpendicular = b - c * c / a
    return {
        "available": True,
        "a_norm2": a,
        "b_norm2": b,
        "c_inner_product": c,
        "gamma": gamma,
        "beta": beta,
        "base_selected_directional_derivative": base_slope,
        "base_sufficient_margin": -gamma * a - base_slope,
        "hinge_selected_directional_derivative": -hinge_energy,
        "selected_hinge_descent": hinge_energy > 0,
        "orthogonal_hinge_energy": perpendicular,
        "negative_alignment": c < 0,
        "negative_alignment_descent_margin": perpendicular - gamma * abs(c)
        if c < 0
        else None,
        "cosine": c / math.sqrt(a * b) if b > 0 else None,
        "direction_norm2": b + 2 * beta * c + beta * beta * a,
        "right_derivative_requires_independent_envelopes": True,
    }


def analyze_geometry(run, expected_fits=46, expected_steps=48):
    paths = sorted((Path(run) / "learning155/gradients").glob("*/*/P/acceptance.json"))
    if len(paths) != expected_fits:
        raise ValueError(f"P ledgers incomplete: {len(paths)} != {expected_fits}")
    rows, inputs, counts, reasons, by_lane = (
        [],
        [],
        Counter(),
        Counter(),
        defaultdict(Counter),
    )
    for path in paths:
        ledger, identity = read_input(path)
        receipt, receipt_id = read_input(path.with_name("receipt.json"))
        if (
            ledger.get("schema") != "origin155_P_acceptance/v1"
            or ledger.get("mode") != "P"
            or ledger.get("comparator") != "current_P_post_base_SGD_theta_B"
            or ledger.get("heldout_used") is not False
        ):
            raise ValueError("unexpected P acceptance contract: " + str(path))
        attempts = ledger["attempts"]
        if len(attempts) != expected_steps or [r["step"] for r in attempts] != list(
            range(1, expected_steps + 1)
        ):
            raise ValueError("P step population mismatch")
        if (
            receipt.get("status") != "completed"
            or receipt.get("updates") != expected_steps
            or receipt["acceptance_ledger"]["sha256"] != identity["sha256"]
        ):
            raise ValueError("P completed receipt mismatch")
        lane, seed = path.parents[2].name, path.parents[1].name
        inputs.append(
            {
                "lane": lane,
                "seed": seed,
                "ledger": identity,
                "receipt": receipt_id,
                "original_gradient_archive_reference": receipt.get("gradient_archive"),
                "original_gradient_archive_rehashed_by_this_analyzer": False,
            }
        )
        for r in attempts:
            out = {
                "lane": lane,
                "seed": seed,
                "step": r["step"],
                "accepted": r["accepted"],
                "reason": r["reason"],
                "analytic_accepted": r.get("analytic_accepted", False),
                "true_ce_slope": r.get("a"),
                "true_hinge_right_derivative": r.get("b"),
                "serialized_before": r.get("before"),
                "serialized_after": r.get("after"),
                "effective_changed_parameters": r.get(
                    "effective_changed_parameters", 0
                ),
                "candidate_bytes_equal_baseline": r.get(
                    "candidate_bytes_equal_baseline"
                ),
                "baseline_sha256": r.get("baseline_sha256"),
                "candidate_sha256": r.get("candidate_sha256"),
            }
            needed = (
                r.get("base_gradient_l2"),
                r.get("hinge_gradient_l2"),
                r.get("gradient_inner_product"),
                r.get("gamma"),
            )
            if all(finite(x) for x in needed):
                g = geometry(needed[0] ** 2, needed[1] ** 2, needed[2], needed[3])
                out["geometry"] = g
                counts["geometry_available"] += int(g["available"])
                if g["available"]:
                    if not finite(r.get("beta")) or not math.isclose(
                        g["beta"], r["beta"], rel_tol=1e-10, abs_tol=1e-11
                    ):
                        raise ValueError("recorded projection beta mismatch")
                    counts["negative_alignment"] += int(g["negative_alignment"])
                    counts["selected_hinge_descent"] += int(g["selected_hinge_descent"])
                    counts["selected_hinge_not_descent"] += int(
                        not g["selected_hinge_descent"]
                    )
                    if finite(r.get("b")):
                        true_descent = r["b"] < 0
                        out["true_hinge_descent"] = true_descent
                        out["selected_vs_true_hinge_derivative_difference"] = (
                            r["b"] - g["hinge_selected_directional_derivative"]
                        )
                        counts["true_hinge_descent"] += int(true_descent)
                        counts["selected_and_true_descent_disagree"] += int(
                            true_descent != g["selected_hinge_descent"]
                        )
                        counts["selected_descent_true_not_descent"] += int(
                            g["selected_hinge_descent"] and not true_descent
                        )
                    if finite(r.get("a")):
                        out["affine_ce_vs_gradient_slope_difference"] = (
                            r["a"] - g["base_selected_directional_derivative"]
                        )
            else:
                out["geometry"] = {
                    "available": False,
                    "reason": "gradient_scalars_not_recorded_before_early_exit",
                }
            if r["accepted"]:
                before, after = r["before"], r["after"]
                if (
                    after["base"] > before["base"]
                    or after["hinge"] > before["hinge"]
                    or after["mse"] != before["mse"]
                    or r["nonpolicy_bytes_equal"] is not True
                    or r["serialization_bytes_equal"] is not True
                ):
                    raise ValueError(
                        "accepted P row violates serialized local-loss contract"
                    )
                out["observed_base_change"] = after["base"] - before["base"]
                out["observed_hinge_change"] = after["hinge"] - before["hinge"]
            elif r.get("fallback_bytes_equal") is not True:
                raise ValueError("rejected P row lacks exact local fallback")
            counts["attempts"] += 1
            counts["accepted"] += int(r["accepted"])
            counts["rejected"] += int(not r["accepted"])
            counts["accepted_byte_changed"] += int(
                r["accepted"] and r.get("candidate_bytes_equal_baseline") is False
            )
            counts["effective_accepted"] += int(
                r["accepted"] and r.get("effective_changed_parameters", 0) > 0
            )
            counts["analytic_accepted"] += int(r.get("analytic_accepted", False))
            reasons[str(r["reason"])] += 1
            by_lane[lane]["attempts"] += 1
            by_lane[lane]["accepted"] += int(r["accepted"])
            by_lane[lane]["reason:" + str(r["reason"])] += 1
            rows.append(out)
    return {
        "status": "completed_ledger_diagnostic",
        "fits": len(paths),
        "counts": dict(counts),
        "reasons": dict(reasons),
        "by_lane": {k: dict(v) for k, v in by_lane.items()},
        "inputs": inputs,
        "rows": rows,
        "comparator": "current_P_post_base_SGD_theta_B",
        "scope": "Actual contemporaneous acceptance scalars and serialized-loss receipts. Original gradient archive references are retained, not reread or reconstructed.",
        "nonsmooth_limit": "Selected autograd subgradient geometry does not establish true hinge descent at ties; the independent line_guard envelope derivative and serialized checks decide.",
        "new_performance_credit": False,
        "final_P_vs_G_dominance_claim": False,
    }


def validate_gate(artifact):
    if (
        artifact.get("schema") != "quartz_gate155_tanh12x8_v1"
        or artifact.get("feature_schema") != "quartz_memory_header155_v1"
        or artifact.get("input_dimension") != 12
        or artifact.get("hidden_dimension") != 8
        or artifact.get("routing_threshold_ms") != 0
    ):
        raise ValueError("wrong frozen gate contract")
    if (
        len(artifact["w1"]) != 8
        or any(len(row) != 12 for row in artifact["w1"])
        or len(artifact["w2"]) != 8
        or len(artifact["b1"]) != 8
    ):
        raise ValueError("wrong frozen gate shape")
    values = (
        [v for row in artifact["w1"] for v in row]
        + artifact["w2"]
        + artifact["b1"]
        + [artifact["b2"]]
    )
    if not all(finite(v) for v in values):
        raise ValueError("nonfinite frozen gate")


def gate_predict(artifact, x):
    return (
        sum(
            v * math.tanh(sum(w * y for w, y in zip(row, x)) + b)
            for v, row, b in zip(artifact["w2"], artifact["w1"], artifact["b1"])
        )
        + artifact["b2"]
    )


def pair_sensitivity(artifact, x, y, blind=False):
    validate_gate(artifact)
    if len(x) != 12 or len(y) != 12 or not all(finite(v) for v in (*x, *y)):
        raise ValueError("invalid causal feature pair")
    if any(abs(v) > 16 for v in (*x, *y)):
        raise ValueError("feature outside the frozen clipped schema")
    x, y = list(x), list(y)
    if blind:
        x[4:], y[4:] = [0.0] * 8, [0.0] * 8
    delta = [v - u for u, v in zip(x, y)]
    linf = max(abs(v) for v in delta)
    lipschitz = sum(
        abs(v) * sum(abs(w) for w in row)
        for v, row in zip(artifact["w2"], artifact["w1"])
    )
    coordinate = sum(
        abs(v) * sum(abs(w * d) for w, d in zip(row, delta))
        for v, row in zip(artifact["w2"], artifact["w1"])
    )
    hidden = sum(
        abs(v) * min(2.0, abs(sum(w * d for w, d in zip(row, delta))))
        for v, row in zip(artifact["w2"], artifact["w1"])
    )
    fx, fy = gate_predict(artifact, x), gate_predict(artifact, y)
    change = abs(fy - fx)
    tolerance = 1e-10 + 1e-10 * max(1.0, abs(fx), abs(fy), coordinate, lipschitz * linf)
    if (
        change > hidden + tolerance
        or hidden > coordinate + tolerance
        or coordinate > lipschitz * linf + tolerance
    ):
        raise ValueError(
            "finite diagnostic violates exact-real sensitivity bounds beyond stated tolerance"
        )
    stable = abs(fx) > hidden
    flip = (fx > 0) != (fy > 0)
    if abs(fx) > hidden + tolerance and flip:
        raise ValueError("raw route flip contradicts strict pair margin")
    return {
        "score_F_features_ms": fx,
        "score_M_features_ms": fy,
        "raw_route_F_features": fx > 0,
        "raw_route_M_features": fy > 0,
        "raw_positive_route_flip": flip,
        "abs_score_change_ms": change,
        "feature_delta": delta,
        "effective_feature_linf_difference": linf,
        "global_linf_lipschitz_ms": lipschitz,
        "global_linf_bound_ms": lipschitz * linf,
        "coordinate_bound_ms": coordinate,
        "signed_hidden_saturation_bound_ms": hidden,
        "F_score_abs_margin_ms": abs(fx),
        "strict_pair_margin_ms": abs(fx) - hidden,
        "exact_real_strict_pair_stability_condition": stable,
        "F_linf_raw_route_radius": abs(fx) / lipschitz if lipschitz else None,
        "floating_bound_check_tolerance_ms": tolerance,
        "floating_bound_checked": True,
        "directed_rounding_enclosure": False,
        "blind_mask_applied": blind,
        "revival_override_included": False,
    }


def contained_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("manifest path escapes run root")
    return path


def analyze_gate_pairs(run, expected_pairs=3680):
    run = Path(run).resolve()
    gate_dir = run / "gate155"
    manifest, manifest_id = read_input(gate_dir / "ACQUISITIONS155.json")
    if (
        manifest.get("pair_count") != expected_pairs
        or len(manifest.get("pairs", {})) != expected_pairs
    ):
        raise ValueError("gate acquisition population incomplete")
    gates, gate_inputs = {}, {}
    for label, filename in (("G", "GATE155.json"), ("C", "BLIND155.json")):
        gate, gate_id = read_input(gate_dir / filename)
        fit, fit_id = read_input(gate_dir / (label + ".fit.json"))
        validate_gate(gate)
        if (
            fit.get("status") != "completed"
            or fit.get("arm") != label
            or fit.get("artifact_sha256") != gate_id["sha256"]
            or fit.get("acquisitions_sha256") != manifest_id["sha256"]
        ):
            raise ValueError("fixed gate training receipt mismatch")
        gates[label] = gate
        gate_inputs[label] = {"artifact": gate_id, "fit_receipt": fit_id}
    rows, inactive, input_pairs = [], [], []
    aggregates = {label: defaultdict(Counter) for label in gates}
    for key, entry in sorted(manifest["pairs"].items()):
        pair, pair_id = read_input(contained_path(run, entry["path"]))
        if (
            pair_id["sha256"] != entry["sha256"]
            or pair.get("status") != "completed"
            or pair.get("failure") is not None
        ):
            raise ValueError("paired input receipt mismatch")
        spec = pair["spec"]
        if spec["id"] != key:
            raise ValueError("acquisition pair identity mismatch")
        input_pairs.append({"id": key, **pair_id})
        f, m = pair["arms"]["F"], pair["arms"]["M"]
        cf, cm = f["final_search"]["controller155"], m["final_search"]["controller155"]
        if (
            f["state_keys"] != m["state_keys"]
            or cf["controller_query_index"] != cm["controller_query_index"]
        ):
            raise ValueError("paired logical state/index mismatch")
        if pair.get("active_training_row") is False:
            if (
                pair.get("features") is not None
                or pair.get("memory_arm_features") is not None
                or pair.get("target_ms") is not None
                or pair.get("exclusion_reason") != "terminal_no_admission"
                or cf.get("memory_admit") is not None
                or cm.get("memory_admit") is not None
                or f["final_search"].get("stop_reason") != "native_terminal"
                or m["final_search"].get("stop_reason") != "native_terminal"
            ):
                raise ValueError("inactive pair is not a retained terminal control")
            inactive.append(
                {
                    "id": key,
                    "spec": spec,
                    "reason": pair["exclusion_reason"],
                    "full_pair_cpu_difference_ms": pair["full_pair_cpu_difference_ms"],
                }
            )
            continue
        if pair.get("active_training_row") is not True:
            raise ValueError("missing explicit active pair status")
        if (
            f["final_search"].get("stop_reason") == "native_terminal"
            or m["final_search"].get("stop_reason") == "native_terminal"
        ):
            raise ValueError("terminal acquisition mislabeled as active")
        x, y = pair["features"], pair["memory_arm_features"]
        if x != cf["feature_vector_used"] or y != cm["feature_vector_used"]:
            raise ValueError(
                "stored feature pair differs from native predecision receipts"
            )
        raw_delta = max(abs(a - b) for a, b in zip(x, y))
        if raw_delta != pair["feature_max_abs_pair_difference"]:
            raise ValueError("feature difference receipt mismatch")
        item = {
            "id": key,
            "spec": spec,
            "features_F": x,
            "features_M": y,
            "raw_feature_linf_difference": raw_delta,
            "target_ms": pair["target_ms"],
            "diagnostic_target_not_a_new_training_label": True,
            "actual_pair_identity_scope": pair.get("counterfactual_identity"),
            "gates": {},
        }
        group = f"{spec['lane']}|{spec['context']}|{spec['resource']}|{spec['cap']}"
        for label, gate in gates.items():
            diagnostic = pair_sensitivity(gate, x, y, blind=(label == "C"))
            item["gates"][label] = diagnostic
            for group_key in ("all_active", group):
                aggregate = aggregates[label][group_key]
                aggregate["pairs"] += 1
                aggregate["raw_positive_route_flips"] += int(
                    diagnostic["raw_positive_route_flip"]
                )
                aggregate["strict_stability_conditions"] += int(
                    diagnostic["exact_real_strict_pair_stability_condition"]
                )
                aggregate["nonzero_effective_feature_differences"] += int(
                    diagnostic["effective_feature_linf_difference"] > 0
                )
        rows.append(item)
    stats = {
        label: {
            "effective_feature_linf_difference": scalar_stats(
                r["gates"][label]["effective_feature_linf_difference"] for r in rows
            ),
            "abs_score_change_ms": scalar_stats(
                r["gates"][label]["abs_score_change_ms"] for r in rows
            ),
            "strict_pair_margin_ms": scalar_stats(
                r["gates"][label]["strict_pair_margin_ms"] for r in rows
            ),
            "coordinate_bound_ms": scalar_stats(
                r["gates"][label]["coordinate_bound_ms"] for r in rows
            ),
            "signed_hidden_saturation_bound_ms": scalar_stats(
                r["gates"][label]["signed_hidden_saturation_bound_ms"] for r in rows
            ),
        }
        for label in gates
    }
    return {
        "status": "completed_observed_feature_pair_diagnostic",
        "planned_pairs": len(input_pairs),
        "active_pairs": len(rows),
        "terminal_control_pairs": len(inactive),
        "acquisition_manifest": manifest_id,
        "frozen_gates": gate_inputs,
        "pair_inputs": input_pairs,
        "feature_names": list(FEATURES),
        "feature_coordinate_abs_difference": {
            name: scalar_stats(
                abs(r["features_F"][i] - r["features_M"][i]) for r in rows
            )
            for i, name in enumerate(FEATURES)
        },
        "by_gate_group": {
            label: {k: dict(v) for k, v in groups.items()}
            for label, groups in aggregates.items()
        },
        "by_gate_statistics": stats,
        "rows": rows,
        "terminal_controls": inactive,
        "evaluation_scope": "Offline fixed G/C applied to both actually observed predecision vectors; acquisition actions were forced controls, so these are not recorded live G/C action flips.",
        "counterfactual_limit": "Separate matched sessions can differ in hardware state, stopping time and historical timing/payoff traces. Matching instructions, state keys and ordinals does not establish exact predecision physical-state identity.",
        "no_new_model_fit": True,
        "no_model_or_threshold_change": True,
        "no_revival_decision_change": True,
        "new_performance_credit": False,
    }


def build_report(
    registry,
    payload_library,
    run,
    phase,
    expected_contexts=1051,
    expected_pairs=3680,
    expected_p_fits=46,
    expected_steps=48,
):
    catalog = build_context_catalog(registry, payload_library, expected_contexts)
    result = {
        "schema": SCHEMA,
        "phase": phase,
        "source": {
            "path": str(Path(__file__).resolve()),
            "sha256": digest(Path(__file__).read_bytes()),
        },
        "scope": "Context-qualified component mutation plus diagnostics on already frozen 155 algorithms; no new scientific trial or performance credit.",
        "catalog": catalog,
        "extensions": {
            "C07": "Selected-gradient orthogonal energy and true-right-derivative separation",
            "C08": "Observed predecision pair score instability with coordinate and signed-hidden bounds",
        },
        "historical_statuses_preserved": True,
        "frozen_models_modified": False,
        "harness_weights_modified": False,
        "new_performance_credit": False,
        "all_historical_algorithms_rerun": False,
    }
    if phase == "prepare":
        result["P_geometry"] = {
            "status": "pending_completed_actual_P_ledgers",
            "rows": None,
        }
        result["gate_pair_instability"] = {
            "status": "pending_completed_actual_pairs_and_frozen_gates",
            "rows": None,
        }
    elif phase == "analyze":
        result["P_geometry"] = analyze_geometry(run, expected_p_fits, expected_steps)
        result["gate_pair_instability"] = analyze_gate_pairs(run, expected_pairs)
    else:
        raise ValueError("unknown report phase")
    return result


def markdown_report(report):
    c = report["catalog"]
    out = [
        "# Origin155 contextual mutation diagnostics",
        "",
        f"Status: `{report['phase']}`. Retained contexts: **{c['contexts']}**. These contexts are not independent trials.",
        "",
        "Every context preserves its exact registry hash/pointer, source identity, inherited status/failure fields, typed component route and payload-resolution status. No whole historical algorithm is claimed rerun and no historical failure is upgraded.",
        "",
        f"Payload objects retained/referenced: {c['payload_library_objects']}/{c['payload_objects_referenced']}. Numeric literals, source text and structured candidate descriptions remain distinct; none alone asserts a complete executable original algorithm.",
        "",
        "## Typed component routes",
        "",
        "| Route | Contexts | Scope |",
        "|---|---:|---|",
    ]
    for route, count in c["route_counts"].items():
        out.append(f"| {route} | {count} | {ROUTES[route][0]} |")
    out += [
        "",
        "## C07: selected-gradient geometry",
        "",
        "For a=||g_B||²>0, b=||g_H||², c=g_B·g_H, gamma>=0 and beta=max(0,gamma−c/a), d=−g_H−beta g_B gives g_B·d=−c−beta a<=−gamma a. Selected hinge descent holds exactly when b+beta c>0. Under c<0 this becomes b−c²/a>gamma|c|: the useful hinge component orthogonal to the base gradient must exceed the imposed base-descent tax.",
        "",
        "This is a smooth-active-branch statement. At a max-envelope tie the chosen autograd subgradient is insufficient. The frozen P implementation independently computes both envelope right derivatives, then checks actual serialized float32 train losses. The comparator is the current P post-base-SGD proposal; independently evolved G is a different trajectory.",
        "",
        "## C08: observed feature-pair sensitivity",
        "",
        "For a fixed tanh gate f(x)=sum_i v_i tanh(w_i·x+b_i)+b, delta=y−x obeys |f(y)−f(x)| <= sum_i |v_i|min(2,|w_i·delta|) <= sum_i |v_i|sum_j|w_ij delta_j| <= L_infinity||delta||_infinity. A strict score margin larger than the bound preserves the raw positive-score route in exact arithmetic. Blind C first zeros features4–11. The ordinal revival override is separate.",
        "",
        "The analysis uses two actually observed predecision vectors from matched F/M acquisitions, then applies the already frozen G/C offline. It diagnoses sensitivity, not an observed live G/C policy flip or an exact physical counterfactual. Hardware state, CPU stopping and historical timing/payoff traces can differ across sessions. Numerical checks include an explicit tolerance and do not enclose rounding error.",
        "",
        "## Actual evidence",
        "",
    ]
    if report["phase"] == "prepare":
        out += [
            "Actual P ledgers and completed gate acquisition/model manifests are pending. No empirical diagnostic values are invented."
        ]
    else:
        p, g = report["P_geometry"], report["gate_pair_instability"]
        out += [
            f"P: {p['fits']} completed ledgers, {p['counts'].get('attempts', 0)} attempts, {p['counts'].get('accepted', 0)} accepted local corrections; reasons and per-step geometry are preserved in JSON.",
            "",
            f"Gate acquisitions: {g['planned_pairs']} completed pairs, {g['active_pairs']} active feature pairs and {g['terminal_control_pairs']} retained terminal controls.",
            "",
            "| Frozen gate | Offline raw-route flips | Active pairs | Strict pair-margin conditions |",
            "|---|---:|---:|---:|",
        ]
        for label in ("G", "C"):
            a = g["by_gate_group"][label]["all_active"]
            out.append(
                f"| {label} | {a.get('raw_positive_route_flips', 0)} | {a['pairs']} | {a.get('strict_stability_conditions', 0)} |"
            )
    out += [
        "",
        "## Evidence boundary",
        "",
        "These are component-resurrection proposals and diagnostics of existing execution receipts. They do not add experiments, tune thresholds, alter models or add mathharness performance credit. Source context is retained; any prospective mutation suggested by the diagnostics requires its own future frozen experiment.",
        "",
    ]
    return "\n".join(out)


def write_reports(output_dir, report):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "MUTATION_CLOSE155.json": json.dumps(
            report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n",
        "MUTATION_CLOSE155.md": markdown_report(report),
    }
    for name, value in files.items():
        path = output_dir / name
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_text(value)
        temporary.replace(path)
    return {
        name: {
            "sha256": digest((output_dir / name).read_bytes()),
            "bytes": (output_dir / name).stat().st_size,
        }
        for name in files
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "analyze"))
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--payload-library", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = build_report(args.registry, args.payload_library, args.run, args.phase)
    files = write_reports(args.output_dir, report)
    print(
        json.dumps(
            {
                "phase": args.phase,
                "contexts": report["catalog"]["contexts"],
                "payload_objects_referenced": report["catalog"][
                    "payload_objects_referenced"
                ],
                "P_status": report["P_geometry"]["status"],
                "gate_status": report["gate_pair_instability"]["status"],
                "files": files,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
