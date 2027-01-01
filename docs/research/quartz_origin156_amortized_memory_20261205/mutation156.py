#!/usr/bin/env python3
"""Source-bound component mutation and offline Origin156 mechanism diagnostics.

No experiment, training, gate/model change, threshold selection, Git operation
or allocation credit occurs here. Outputs are future recipes and observations
of already completed, source-bound receipts. All input bytes remain untouched.
"""

from __future__ import annotations
import argparse, copy, hashlib, json, math, statistics
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = "origin156_contextual_mutation_diagnostics/v1"
CURRENT_IDS = tuple(
    f"N156-{prefix}{i:02d}" for prefix in ("R", "C") for i in range(1, 11)
)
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
COST_COORDINATES = ("kind", "window", "lane", "context", "queries", "cap", "resource")
MAIN_CONTEXT_LENGTHS = {
    "cold": 1,
    "repeat_root": 2,
    "repeat8": 8,
    "repeat32": 32,
    "forward_descendant": 2,
    "trained_epoch": 2,
}
PARITY_FIELDS = (
    "policy_equal",
    "chosen_equal",
    "root_value_equal",
    "model_identity_equal",
    "logical_iterations_equal",
)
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
    "past_pair_4_5",
    "past_pair_7_9",
)
ROUTES = {
    "audit": (
        "reserve",
        (),
        "Retain sampled rejected-node audits and explicit inclusion probabilities as a separately costed proposal.",
        "Deterministic revival does not supply randomized counterfactual coverage.",
    ),
    "control": (
        "selected_control_component",
        ("immutable_binding", "past_pair_gate"),
        "Retain matched rule, model, root and resource controls with whole-process and temporal-blind comparisons.",
        "Matched logical inputs do not equate hardware state or timing-dependent histories.",
    ),
    "cost_gate": (
        "selected_gate_component",
        ("past_pair_gate", "immutable_binding"),
        "Retain causal paid headers and a113-parameter lagged pair gate; diagnose feature variation and complete cost.",
        "Gate training target is the final operation; whole-session cost includes binding, acquisition and teardown separately.",
    ),
    "demand": (
        "selected_exact_memory_component",
        ("immutable_binding", "past_pair_gate"),
        "Retain exact owned evaluator payloads and fresh live search statistics; permit future retrieval under compatible immutable identity.",
        "Cached evaluator reuse is not rerunning every pruned branch or importing empirical visits.",
    ),
    "entropy": (
        "reserve",
        (),
        "Retain information/synchronization features as paid prospective observations with a separate contract.",
        "No entropy statistic alone establishes decision gain or literal thermodynamic savings.",
    ),
    "identity": (
        "selected_identity_component",
        ("immutable_binding",),
        "Separate immutable complete model/gate bytes from ordinal and trace state; reset trace on successful rebind.",
        "A digest or board-only key is not equality, and an old evaluator epoch is not valid current evidence.",
    ),
    "incremental": (
        "reserve",
        (),
        "Preserve exact metadata indexing or incremental lookup recipes and charge index maintenance.",
        "Current measured binding does not implement every historical sparse index.",
    ),
    "learning": (
        "selected_guarded_head_component",
        ("guarded_cached_Q",),
        "Preserve useful decision-aware gradients; compare P and algebraic cached Q at each arm own post-base state with the same serialized local guard.",
        "Selected subgradient descent is distinct from hinge right derivative; own-state safety does not imply heldout improvement or final P/Q dominance.",
    ),
    "model": (
        "reserve",
        (),
        "Retain CTM/CMM/plastic/SNN or other evaluator-state ideas as typed future model/epoch recipes requiring actual training.",
        "The pair trace and frozen-hidden snapshot are not those complete cognitive architectures.",
    ),
    "proof": (
        "reserve",
        (),
        "Preserve exact rule/history/proof obligations before any future transport, merge or branch reuse.",
        "An unfinished proof or neural prediction cannot become an exact value or duplicate visit evidence.",
    ),
    "receipt": (
        "selected_accounting_component",
        ("immutable_binding", "past_pair_gate", "guarded_cached_Q"),
        "Retain logical/physical/whole-process cost and original-gradient accounting with source-bound component IDs.",
        "Physical call savings alone do not establish all-in CPU savings, and nested timers cannot be added twice.",
    ),
    "retention": (
        "selected_revival_with_retention_reserve",
        ("past_pair_gate",),
        "Retain compatible dormant payloads, paid ordinal revival and future finite-horizon retention/conditional-write proposals.",
        "A revival opportunity is not guaranteed branch resurrection or a calibrated value-of-information estimate.",
    ),
    "risk": (
        "selected_point_gate_with_risk_reserve",
        ("past_pair_gate",),
        "Use actual paired features and fixed-gate margins as diagnostics; preserve calibrated risk control as a distinct future proposal.",
        "A point estimate or input Lipschitz margin is not a prediction-error confidence interval.",
    ),
    "runtime": (
        "selected_binding_with_runtime_reserve",
        ("immutable_binding",),
        "Amortize immutable parsing/loading through explicit bindings; preserve asynchronous or batched proposals separately.",
        "Binding changes physical continuation; whole lifecycle receipts determine observed cost.",
    ),
    "symmetry": (
        "identity_guard_selected_transform_reserve",
        ("immutable_binding",),
        "Keep typed action/history/rule identity; retain symmetry transport only with independently verified obligations.",
        "Fresh root keys do not establish independence of all symmetry or trajectory components.",
    ),
    "transaction": (
        "selected_failure_preservation_component",
        ("immutable_binding", "guarded_cached_Q"),
        "Preserve failed preflight state, original outcome and post-base fallback bytes under new consumers.",
        "Missing, failed, censored and void records remain unresolved outcomes rather than success, loss or draw.",
    ),
    "current_stage_recipe": (
        "retained_current_stage_component",
        (),
        "Retain the exact current stage construction and its status; attach observed mechanisms without asserting whole-candidate execution.",
        "A coding-stage record may be a numerical reserve; its original status remains authoritative.",
    ),
}
FINAL155_ROUTES = {
    "N155-C01": "control",
    "N155-C02": "identity",
    "N155-C03": "control",
    "N155-C04": "transaction",
    "N155-C05": "risk",
    "N155-C06": "learning",
    "N155-C07": "learning",
    "N155-C08": "risk",
    "N155-C09": "receipt",
    "N155-C10": "receipt",
    "N155-R01": "cost_gate",
    "N155-R02": "risk",
    "N155-R03": "receipt",
    "N155-R04": "retention",
    "N155-R05": "retention",
    "N155-R06": "learning",
    "N155-R07": "learning",
    "N155-R08": "audit",
    "N155-R09": "model",
    "N155-R10": "model",
}
CURRENT_ROUTES = {
    "N156-R01": "identity",
    "N156-R02": "receipt",
    "N156-R03": "learning",
    "N156-R04": "learning",
    "N156-R05": "learning",
    "N156-R06": "learning",
    "N156-R07": "learning",
    "N156-R08": "retention",
    "N156-R09": "cost_gate",
    "N156-R10": "model",
    "N156-C01": "model",
    "N156-C02": "model",
    "N156-C03": "retention",
    "N156-C04": "retention",
    "N156-C05": "current_stage_recipe",
}
# Only these particular R constructions have a current production consumer.
CURRENT_SELECTED = {
    "N156-R01": ("immutable_binding",),
    "N156-R03": ("guarded_cached_Q",),
    "N156-R07": ("guarded_cached_Q",),
    "N156-R09": ("past_pair_gate",),
}


def need(value, message):
    if not value:
        raise ValueError(message)


def canonical(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return hashlib.sha256(x).hexdigest()


def escaped(x):
    return str(x).replace("~", "~0").replace("/", "~1")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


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


def read_input(path):
    p = Path(path).resolve()
    need(not p.is_relative_to("/mnt"), "mounted backup/NAS input outside this task")
    before = p.stat()
    raw = p.read_bytes()
    after = p.stat()
    need(
        (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        "input changed during read",
    )
    return json.loads(raw), {"path": str(p), "sha256": digest(raw), "bytes": len(raw)}


def bound_read(identity):
    obj, actual = read_input(identity["path"])
    need(
        actual["sha256"] == identity["sha256"],
        "source bytes changed: " + str(identity["path"]),
    )
    if "bytes" in identity:
        need(actual["bytes"] == identity["bytes"], "source byte length changed")
    return obj, actual


def pointer(obj, path):
    need(path == "" or path.startswith("/"), "invalid JSON pointer")
    for token in path.split("/")[1:]:
        key = token.replace("~1", "/").replace("~0", "~")
        obj = obj[int(key)] if isinstance(obj, list) else obj[key]
    return obj


def stats(values):
    values = list(values)
    need(all(finite(v) for v in values), "nonfinite diagnostic statistic")
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "median": statistics.median(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
        "max": max(values) if values else None,
    }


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
    kind = (
        "exact_AST_source_segment"
        if isinstance(value, dict) and "source_segment" in value
        else "structured_registry_payload"
        if isinstance(value, dict)
        else "literal_text_payload"
        if isinstance(value, str)
        else "registry_numeric_literal_only"
        if type(value) in (int, float)
        else "other_literal_" + type(value).__name__
    )
    return {
        "payload_sha256": key,
        "identity_convention": convention,
        "kind": kind,
        "complete_executable_original_algorithm_verified": False,
    }


def recipe(route, current_id=None):
    need(route in ROUTES, "unknown typed route " + str(route))
    disposition, consumers, operation, guard = ROUTES[route]
    if current_id is not None:
        consumers = CURRENT_SELECTED.get(current_id, ())
        disposition = (
            "current_component_has_production_consumer"
            if consumers
            else "current_construction_retained_without_whole_execution_claim"
        )
    return {
        "route": route,
        "disposition": disposition,
        "selected_component_consumers": list(consumers),
        "operation": operation,
        "failure_guard": guard,
        "whole_candidate_rerun": False,
        "historical_failure_status_upgraded": False,
        "new_performance_credit": False,
        "scope": "Component recipe and shared-consumer evidence only; original candidate status and payload remain unmodified.",
    }


def build_catalog(
    recovery_path,
    parent_mutation_path,
    harness_path,
    *,
    final=False,
    expected_historic=1051,
    expected_parent=20,
    expected_current=CURRENT_IDS,
):
    recovery, rid = read_input(recovery_path)
    parent, pid = read_input(parent_mutation_path)
    harness, hid = read_input(harness_path)
    need(
        recovery["schema"] == "origin156_context_component_recovery/v1"
        and recovery["history_preserved"] is True
        and recovery["empirical_credit"] is False,
        "recovery identity/scope",
    )
    need(
        recovery["parent_mutation_sha256"] == pid["sha256"],
        "parent mutation bytes changed",
    )
    ph, phid = bound_read(harness["parent"])
    need(recovery["parent_harness_sha256"] == phid["sha256"], "parent harness changed")
    pc = parent["catalog"]
    need(
        pc["contexts"] == len(pc["entries"]) == expected_historic,
        "historical context census",
    )
    need(
        parent["all_historical_algorithms_rerun"] is False
        and pc["all_whole_candidates_rerun"] is False,
        "unexpected parent whole-replay claim",
    )
    registry, registry_id = bound_read(pc["registry"])
    library, library_id = bound_read(pc["payload_library"])
    payloads = library["source_payloads"]
    payload_manifest = {
        k: {
            **payload_identity(k, v),
            "source": {
                "library": library_id,
                "json_pointer": "/source_payloads/" + escaped(k),
            },
        }
        for k, v in payloads.items()
    }
    need(
        len(payloads)
        == pc["payload_library_objects"]
        == recovery["retained_payload_objects"],
        "payload object census",
    )
    need(
        len(registry["records"]) == registry["record_count"] == expected_historic,
        "registry context census",
    )
    need(
        len(recovery["entries"])
        == recovery["contexts"]
        == expected_historic + expected_parent,
        "recovered population",
    )
    need(len(ph["candidates"]) == expected_parent, "parent final candidate census")
    entries = []
    seen = set()
    parent_seen = set()
    final_seen = set()
    routes = Counter()
    payload_status = Counter()
    for i, recovered in enumerate(recovery["entries"]):
        cid = recovered["context_id"]
        need(cid not in seen, "duplicate recovered context")
        seen.add(cid)
        need(
            recovered["whole_candidate_rerun"] is False
            and recovered["new_performance_credit"] is False,
            "recovery falsely upgrades execution",
        )
        source = {
            "recovery": rid,
            "json_pointer": f"/entries/{i}",
            "entry_canonical_sha256": digest(canonical(recovered)),
        }
        if cid.startswith("final155::"):
            need(
                recovered["source_sha256"] == phid["sha256"], "final155 source identity"
            )
            old = pointer(ph, recovered["parent_pointer"])
            candidate = recovered["candidate_id"]
            need(
                candidate in ph["candidates"]
                and old == ph["candidates"][candidate] == recovered["original_record"],
                "final155 exact record changed",
            )
            need(candidate not in final_seen, "duplicated final155 candidate")
            final_seen.add(candidate)
            need(candidate in FINAL155_ROUTES, "unmapped final155 candidate")
            route = FINAL155_ROUTES[candidate]
            resolved = {
                "parent_harness": phid,
                "parent_pointer": recovered["parent_pointer"],
                "original_record": copy.deepcopy(old),
                "payload_status": "embedded_final155_candidate_record_no_whole_algorithm_assertion",
            }
        else:
            need(
                recovered["source_sha256"] == pid["sha256"],
                "historical source identity",
            )
            old = pointer(parent, recovered["parent_pointer"])
            need(
                old["context_id"] == cid and cid not in parent_seen,
                "historical source context mismatch",
            )
            parent_seen.add(cid)
            need(
                recovered["candidate_id"] == old["candidate_id"]
                and recovered["component_mutation"] == old["component_mutation"]
                and recovered["original_status_failure_and_prior_fields"]
                == old["original_status_failure_and_prior_fields"]
                and recovered["payload_resolution_status"]
                == old["payload_resolution"]["status"],
                "historical record component/status changed",
            )
            src = old["source"]
            need(src["registry"] == pc["registry"], "parent registry source changed")
            wrapper = pointer(registry, src["json_pointer"])
            record = wrapper["record"]
            need(
                wrapper["context_id"] == cid
                and digest(canonical(wrapper)) == src["wrapper_canonical_sha256"]
                and digest(canonical(record)) == src["record_canonical_sha256"],
                "original registry wrapper identity",
            )
            for k, v in old["original_status_failure_and_prior_fields"].items():
                need(
                    k in record and record[k] == v,
                    "original failure/status/prior not preserved",
                )
            resolution = old["payload_resolution"]
            need(
                resolution["library"] == pc["payload_library"],
                "payload library identity",
            )
            for ref in resolution["references"]:
                key = ref["payload_sha256"]
                need(
                    key in payload_manifest
                    and pointer(record, ref["reference_pointer"]) == key,
                    "payload reference pointer mismatch",
                )
            for resolved_payload in resolution["resolved"]:
                actual = payload_manifest[resolved_payload["payload_sha256"]]
                need(
                    all(
                        resolved_payload[k] == actual[k]
                        for k in ("payload_sha256", "identity_convention", "kind")
                    ),
                    "payload resolution type changed",
                )
            route = old["component_mutation"]["route"]
            payload_status[resolution["status"]] += 1
            resolved = {
                "parent_mutation": pid,
                "parent_pointer": recovered["parent_pointer"],
                "original_parent_catalog_entry": copy.deepcopy(old),
                "original_registry_wrapper": copy.deepcopy(wrapper),
                "payload_status": resolution["status"],
            }
        routes[route] += 1
        entries.append(
            {
                "context_id": cid,
                "candidate_id": recovered["candidate_id"],
                "source": source,
                "original_recovery_entry": copy.deepcopy(recovered),
                "resolved_parent": resolved,
                "mutation_recipe": recipe(route),
                "whole_candidate_rerun": False,
                "new_performance_credit": False,
            }
        )
    need(
        parent_seen == {e["context_id"] for e in pc["entries"]}
        and final_seen == set(ph["candidates"]),
        "historical/final source coverage",
    )
    expected = set(expected_current)
    current = harness["candidates"]
    need(set(current) <= expected, "unexpected current stage candidate")
    missing = sorted(expected - set(current))
    if final:
        need(not missing, "final closure requires all current stage candidates")
    current_entries = []
    for cid, record in sorted(current.items()):
        route = CURRENT_ROUTES.get(cid, "current_stage_recipe")
        current_entries.append(
            {
                "context_id": "current156::" + cid,
                "candidate_id": cid,
                "source": {
                    "harness": hid,
                    "json_pointer": "/candidates/" + escaped(cid),
                    "record_canonical_sha256": digest(canonical(record)),
                },
                "original_record": copy.deepcopy(record),
                "mutation_recipe": recipe(route, cid),
                "whole_candidate_rerun": False,
                "new_performance_credit": False,
            }
        )
    return {
        "schema": "origin156_complete_component_catalog/v1",
        "sources": {
            "recovery": rid,
            "parent_mutation": pid,
            "parent_harness": phid,
            "current_harness_snapshot": hid,
            "registry": registry_id,
            "payload_library": library_id,
        },
        "recovered_contexts": len(entries),
        "historical_contexts": expected_historic,
        "final155_contexts": expected_parent,
        "current_stage_candidates": len(current_entries),
        "expected_current_stage_candidates": len(expected),
        "missing_current_candidates": missing,
        "final_context_coverage_complete": not missing,
        "total_available_contexts": len(entries) + len(current_entries),
        "expected_final_contexts": expected_historic + expected_parent + len(expected),
        "retained_payload_objects": len(payloads),
        "payload_kind_counts": dict(
            Counter(p["kind"] for p in payload_manifest.values())
        ),
        "payload_resolution_counts": dict(payload_status),
        "route_counts": dict(routes),
        "payload_manifest": payload_manifest,
        "recovered_entries": entries,
        "current_entries": current_entries,
        "all_whole_candidates_rerun": False,
        "population_is_independent_trials": False,
        "original_payload_preservation": "Complete library file bytes rehashed; every retained value canonical identity and original source pointer checked. Numeric-only and unresolved contexts stay distinct; source file is retained rather than rewritten.",
        "status_preservation": "Original recovery, parent catalog and registry records are copied without mutation; new recipes are separate objects.",
    }


def geometry(a, b, c, gamma):
    need(
        all(finite(x) for x in (a, b, c, gamma)) and a >= 0 and b >= 0 and gamma >= 0,
        "invalid gradient geometry",
    )
    need(
        c * c <= a * b + 1e-11 * max(1.0, a * b, c * c),
        "gradient scalars violate Cauchy-Schwarz",
    )
    if a == 0:
        need(abs(c) <= 1e-12, "nonzero cross term with zero base gradient")
        return {"available": False, "reason": "zero_base_head_gradient"}
    beta = max(0.0, gamma - c / a)
    perp = b - c * c / a
    hinge = -b - beta * c
    return {
        "available": True,
        "base_norm2": a,
        "hinge_norm2": b,
        "inner_product": c,
        "gamma": gamma,
        "beta": beta,
        "base_selected_derivative": -c - beta * a,
        "hinge_selected_derivative": hinge,
        "selected_hinge_descent": hinge < 0,
        "orthogonal_hinge_energy": perp,
        "negative_alignment": c < 0,
        "negative_alignment_descent_margin": perp - gamma * abs(c) if c < 0 else None,
        "direction_norm2": b + 2 * beta * c + beta * beta * a,
        "cosine": c / math.sqrt(a * b) if b > 0 else None,
        "true_hinge_derivative_requires_independent_envelopes": True,
    }


def validate_gate(a, label):
    dim, h = (12, 8) if label == "G" else (14, 7)
    need(
        a["schema"]
        == (
            "quartz_gate155_tanh12x8_v1"
            if label == "G"
            else "quartz_gate156_paircorr14x7_v1"
        )
        and a["input_dimension"] == dim
        and a["hidden_dimension"] == h,
        "gate schema/shape",
    )
    need(
        len(a["w1"]) == len(a["b1"]) == len(a["w2"]) == h
        and all(len(row) == dim for row in a["w1"]),
        "gate parameter shape",
    )
    values = [v for row in a["w1"] for v in row] + a["b1"] + a["w2"] + [a["b2"]]
    need(
        len(values) == a["trainable_parameters"] == 113
        and all(finite(v) for v in values),
        "gate actual113 parameters",
    )
    need(a["routing_threshold_ms"] == 0, "gate frozen threshold")
    if label != "G":
        need(
            a["trace_pairs"] == [[4, 5], [7, 9]]
            and a["trace_decays"] == [0.5, 0.9]
            and a["trace_input_lag"] == 1,
            "gate lagged-pair contract",
        )


def effective_features(x, label):
    need(
        len(x) == 14 and all(finite(v) and abs(v) <= 16 for v in x),
        "invalid fourteen-dimensional pair features",
    )
    return (
        list(x[:12])
        if label == "G"
        else list(x[:12]) + [0.0, 0.0]
        if label == "B"
        else list(x)
    )


def gate_predict(a, x):
    return (
        sum(
            v * math.tanh(sum(w * y for w, y in zip(row, x)) + b)
            for v, row, b in zip(a["w2"], a["w1"], a["b1"])
        )
        + a["b2"]
    )


def pair_sensitivity(a, x, y, label):
    validate_gate(a, label)
    x, y = effective_features(x, label), effective_features(y, label)
    delta = [b - a for a, b in zip(x, y)]
    fx, fy = gate_predict(a, x), gate_predict(a, y)
    linf = max(abs(v) for v in delta)
    lip = sum(abs(v) * sum(abs(w) for w in row) for v, row in zip(a["w2"], a["w1"]))
    coordinate = sum(
        abs(v) * sum(abs(w * d) for w, d in zip(row, delta))
        for v, row in zip(a["w2"], a["w1"])
    )
    hidden = sum(
        abs(v) * min(2.0, abs(sum(w * d for w, d in zip(row, delta))))
        for v, row in zip(a["w2"], a["w1"])
    )
    tol = 1e-10 + 1e-10 * max(1.0, abs(fx), abs(fy), coordinate, lip * linf)
    need(
        abs(fy - fx) <= hidden + tol
        and hidden <= coordinate + tol
        and coordinate <= lip * linf + tol,
        "floating pair sensitivity violated",
    )
    flip = (fx > 0) != (fy > 0)
    need(not (abs(fx) > hidden + tol and flip), "route flip outside strict pair margin")
    return {
        "score_F_features_ms": fx,
        "score_M_features_ms": fy,
        "raw_route_flip": flip,
        "feature_linf_difference": linf,
        "abs_score_change_ms": abs(fy - fx),
        "coordinate_bound_ms": coordinate,
        "signed_hidden_bound_ms": hidden,
        "strict_pair_margin_ms": abs(fx) - hidden,
        "global_linf_lipschitz_ms": lip,
        "nominal_real_margin_condition": abs(fx) > hidden,
        "strict_stability_condition": abs(fx) > hidden + tol,
        "floating_boundary_unresolved": hidden < abs(fx) <= hidden + tol,
        "stability_scope": "Tolerance-adjusted floating diagnostic; the real-arithmetic inequality is separate and no directed-rounding certificate is asserted.",
        "floating_check_tolerance_ms": tol,
        "directed_rounding_enclosure": False,
        "revival_override_included": False,
    }


def macro(rows, key):
    by = defaultdict(list)
    for row in rows:
        need(finite(row[key]), "nonfinite macro " + key)
        by[row["lane"]].append(row[key])
    lanes = {k: statistics.fmean(v) for k, v in by.items()}
    missing = [f for f in FAMILIES if not any(family(l) == f for l in lanes)]
    families = {
        f: statistics.fmean(v for l, v in lanes.items() if family(l) == f)
        for f in FAMILIES
        if f not in missing
    }
    return {
        "lanes": lanes,
        "families": families,
        "macro": None if missing else statistics.fmean(families.values()),
        "missing_families": missing,
        "scope": "within-lane average, equal lanes within family, all six families equally; missing families do not renormalize",
    }


def cost_tradeoff(candidate_cpu, baseline_cpu, candidate_physical, baseline_physical):
    need(
        all(
            type(v) is int and v >= 0
            for v in (
                candidate_cpu,
                baseline_cpu,
                candidate_physical,
                baseline_physical,
            )
        )
        and min(candidate_cpu, baseline_cpu) > 0,
        "invalid whole CPU/count",
    )
    fewer = candidate_physical < baseline_physical
    faster = candidate_cpu < baseline_cpu
    return {
        "cpu_ratio": candidate_cpu / baseline_cpu,
        "whole_cpu_saving_ns": baseline_cpu - candidate_cpu,
        "physical_calls_saved": baseline_physical - candidate_physical,
        "fewer_evaluations": fewer,
        "lower_complete_cpu": faster,
        "classification": (
            "fewer_evaluations_and_lower_complete_cpu"
            if faster
            else "fewer_evaluations_without_complete_cpu_gain"
        )
        if fewer
        else (
            "lower_complete_cpu_without_fewer_evaluations"
            if faster
            else "no_complete_cpu_gain_or_physical_reduction"
        ),
    }


def cost_pair_ids(spec, comparison):
    semantic = f"{spec['kind']}|{spec['lane']}|{spec['context']}|n{spec['queries']}|{spec['cap']}|{spec['resource']}|{comparison}"
    return f"w{spec['window']}|{semantic}", semantic


def expected_cost_pairs(lookup, windows, production_population):
    """Reconstruct the frozen comparison population from source-bound raw cells."""
    banks = defaultdict(dict)
    lanes = set()
    for sid, row in lookup.items():
        c = row["cell"]
        need(c["kind"] in ("main", "binding"), "unknown cost kind")
        need(
            type(c["window"]) is int
            and 0 <= c["window"] < windows
            and type(c["queries"]) is int
            and c["queries"] > 0,
            "cost window/length",
        )
        need(
            c["cap"] == 16 and c["resource"] in ("fixed_logical", "cpu"),
            "cost cap/resource",
        )
        family(c["lane"])
        lanes.add(c["lane"])
        key = tuple(c[k] for k in COST_COORDINATES)
        if c["kind"] == "main":
            need(c.get("binding_scope") is None, "main cost has binding label")
            label = c["arm"]
        else:
            need(c["arm"] == "G", "binding arm changed")
            label = c["binding_scope"]
        need(label not in banks[key], "duplicate raw paired label")
        banks[key][label] = sid
    if production_population:
        need(
            len(lanes) == 23 and {family(lane) for lane in lanes} == set(FAMILIES),
            "cost declared lane/family population",
        )
        required = {
            (kind, w, lane, ctx, n, 16, res)
            for w in range(windows)
            for lane in lanes
            for res in ("fixed_logical", "cpu")
            for kind, ctx, n in [
                ("main", ctx, n) for ctx, n in MAIN_CONTEXT_LENGTHS.items()
            ]
            + [("binding", "repeat_root", n) for n in (1, 2, 8, 32)]
        }
        need(set(banks) == required, "cost declared context/window population")
    expected = {"COST_PAIRS156": {}, "BINDING_PAIRS156": {}}
    for key, bank in banks.items():
        kind = key[0]
        comparisons = MAIN_COMPARISONS if kind == "main" else BINDING_COMPARISONS
        need(
            set(bank) == {label for pair in comparisons for label in pair},
            "cost raw paired label population",
        )
        name = "COST_PAIRS156" if kind == "main" else "BINDING_PAIRS156"
        for candidate, baseline in comparisons:
            comparison = candidate + "/" + baseline
            sid = bank[candidate]
            pid, semantic = cost_pair_ids(lookup[sid]["cell"], comparison)
            need(pid not in expected[name], "duplicate expected cost pair")
            expected[name][pid] = {
                "candidate_id": sid,
                "base_id": bank[baseline],
                "comparison": comparison,
                "semantic_id": semantic,
            }
    if production_population:
        need(
            len(expected["COST_PAIRS156"]) == 1656 * windows
            and len(expected["BINDING_PAIRS156"]) == 920 * windows,
            "frozen pair population",
        )
    return expected, sorted(lanes)


def cost_diagnostics(
    results, results_identity, results_path, expected_cells_per_window=2116
):
    windows = results["windows"]
    suffix = "ALL" if windows == 2 else "WINDOW0"
    lookup = {}
    sources = {}
    query_counts = Counter()
    trace = defaultdict(lambda: defaultdict(list))
    memory = defaultdict(list)
    binding_counts = Counter()
    need(type(windows) is int and windows in (1, 2), "cost measurement windows")
    for sid, identity in sorted(results["raw_cost"].items()):
        cell, actual = bound_read(identity)
        need(
            cell["schema"] == "origin156_cost/v1"
            and cell["cell"]["id"] == sid
            and cell["plan_sha256"] == results["plan_sha256"]
            and cell["binary_sha256"] == results["binary_sha256"],
            "cost source/context mismatch",
        )
        need(
            cell["status"] == "completed"
            and cell["failure"] is None
            and cell["native_process"]["exit_code"] == 0,
            "cost receipt incomplete",
        )
        need(
            cell["allin_cpu_ns"]
            == cell["native_process"]["cpu_ns"] + cell["client_cpu_ns"],
            "whole CPU nested/double count",
        )
        need(
            cell["physical_calls"] == sum(q["evaluator_calls"] for q in cell["queries"])
            and cell["logical_iterations"]
            == sum(q["iterations"] for q in cell["queries"]),
            "cost work sum",
        )
        spec = cell["cell"]
        sources[sid] = actual
        lookup[sid] = {
            "cell": spec,
            "raw": actual,
            "cpu": cell["allin_cpu_ns"],
            "physical": cell["physical_calls"],
            "logical": cell["logical_iterations"],
        }
        binding_counts[spec.get("binding_scope", "main:" + spec["arm"])] += len(
            cell["binding_events"]
        )
        for q in cell["queries"]:
            query_counts["queries"] += 1
            query_counts["terminal"] += int(q["stop_reason"] == "native_terminal")
            for key in (
                "stale_evaluator_hits",
                "historical_visits_imported",
                "initial_live_visits",
                "initial_live_w",
                "initial_live_m2",
            ):
                need(q["memory"][key] == 0, "stale/historical statistics reintroduced")
                memory[key].append(q["memory"][key])
            ctl = q[
                "controller155"
                if spec.get("binding_scope") == "legacy155"
                else "controller156"
            ]
            group = "|".join(
                map(
                    str,
                    (spec["arm"], spec["context"], spec["queries"], spec["resource"]),
                )
            )
            if spec["arm"] in ("T", "B") and q["stop_reason"] != "native_terminal":
                before = ctl["trace_before"]
                raw = ctl["feature_vector_before_blinding"]
                used = ctl["feature_vector_used"]
                need(
                    raw[-2:] == before
                    and (
                        used == raw
                        if spec["arm"] == "T"
                        else used == raw[:-2] + [0.0, 0.0]
                    ),
                    "trace causal/blind input mismatch",
                )
                trace[group]["pair_4_5"].append(before[0])
                trace[group]["pair_7_9"].append(before[1])
                trace[group]["event_index"].append(ctl["trace_event_index"])
                trace[group]["lag_zero"].append(int(before == [0.0, 0.0]))
                trace[group]["binding_reset_query"].append(
                    int(ctl["trace_event_index"] == 0)
                )
            query_counts["memory_admitted"] += int(ctl["memory_admit"] is True)
            query_counts["revival_due"] += int(ctl.get("revival_due") is True)
    need(
        len(lookup) == results["cost_cells"] == expected_cells_per_window * windows,
        "cost population mismatch",
    )
    production_population = expected_cells_per_window == 2116
    expected, declared_lanes = expected_cost_pairs(
        lookup, windows, production_population
    )
    expected_total = sum(len(v) for v in expected.values())
    need(
        expected_total == results["paired_contrasts"],
        "expected pair count disagrees with results",
    )
    pair_sources = {}
    groups = defaultdict(list)
    binding_horizon = []
    classifications = Counter()
    epoch = []
    pair_count = 0
    seen = set()
    parity_violations = []
    parity_equal_count = 0
    for name in ("COST_PAIRS156", "BINDING_PAIRS156"):
        pairs, pid = read_input(
            Path(results_path).parent / (name + "_" + suffix + ".json")
        )
        pair_sources[name] = pid
        need(
            type(pairs) is list and len(pairs) == len(expected[name]),
            "cost pair file population mismatch",
        )
        observed_ids = set()
        observed_sources = set()
        for p in pairs:
            need(
                p["id"] not in seen
                and (p["candidate_id"], p["base_id"]) not in observed_sources,
                "duplicate cost pair",
            )
            need(p["id"] in expected[name], "unexpected cost pair id/file kind")
            declared = expected[name][p["id"]]
            need(
                all(
                    p[k] == declared[k]
                    for k in ("candidate_id", "base_id", "comparison", "semantic_id")
                )
                and p["measurement_id"] == p["id"],
                "cost pair semantic labels changed",
            )
            seen.add(p["id"])
            observed_ids.add(p["id"])
            observed_sources.add((p["candidate_id"], p["base_id"]))
            a, b = lookup[p["candidate_id"]], lookup[p["base_id"]]
            need(
                all(
                    p[key] == a["cell"][key] == b["cell"][key]
                    for key in COST_COORDINATES
                )
                and p["family"] == family(p["lane"]),
                "cost pair coordinates changed",
            )
            need(
                p["binding_scopes"]
                == {
                    "candidate": a["cell"].get("binding_scope"),
                    "baseline": b["cell"].get("binding_scope"),
                },
                "cost pair binding labels changed",
            )
            need(
                p["candidate_raw"]["sha256"] == a["raw"]["sha256"]
                and p["baseline_raw"]["sha256"] == b["raw"]["sha256"]
                and Path(p["candidate_raw"]["path"]).resolve() == Path(a["raw"]["path"])
                and Path(p["baseline_raw"]["path"]).resolve() == Path(b["raw"]["path"]),
                "cost pair raw source mismatch",
            )
            raw_sha = {"candidate": a["raw"]["sha256"], "baseline": b["raw"]["sha256"]}
            need(
                p["raw_sha256"] == raw_sha
                and p["pair_sha256"] == digest(canonical(raw_sha)),
                "cost pair raw digest linkage",
            )
            metric = cost_tradeoff(a["cpu"], b["cpu"], a["physical"], b["physical"])
            need(
                p["cpu_ratio"] == metric["cpu_ratio"],
                "cost pair CPU aggregation mismatch",
            )
            need(
                p["candidate_logical_iterations"] == a["logical"]
                and p["baseline_logical_iterations"] == b["logical"],
                "cost logical accounting mismatch",
            )
            equality = p["query_equality"]
            need(
                set(equality) == set(PARITY_FIELDS)
                and all(type(v) is bool for v in equality.values()),
                "cost parity claim shape",
            )
            need(
                type(p["fixed_logical_parity"]) is bool
                and p["fixed_logical"] is (p["resource"] == "fixed_logical")
                and p["fixed_logical_parity"]
                == (p["resource"] == "fixed_logical" and all(equality.values())),
                "cost parity claim inconsistency",
            )
            need(
                not equality["logical_iterations_equal"]
                or a["logical"] == b["logical"],
                "cost parity contradicts raw logical totals",
            )
            parity_equal_count += int(p["fixed_logical_parity"])
            if p["resource"] == "fixed_logical" and not p["fixed_logical_parity"]:
                parity_violations.append(p["id"])
            row = {
                "id": p["id"],
                "lane": p["lane"],
                "family": family(p["lane"]),
                "window": p["window"],
                "queries": p["queries"],
                "comparison": p["comparison"],
                "context": p["context"],
                "resource": p["resource"],
                "kind": p["kind"],
                **metric,
                "log2_cpu_ratio": math.log2(metric["cpu_ratio"]),
                "cpu_saving_ns_per_query": metric["whole_cpu_saving_ns"] / p["queries"],
                "same_logical_work": a["logical"] == b["logical"],
                "fixed_logical_parity": p["fixed_logical_parity"],
                "candidate_raw": a["raw"],
                "baseline_raw": b["raw"],
            }
            key = "|".join(
                map(
                    str,
                    (
                        p["kind"],
                        p["comparison"],
                        p["resource"],
                        p["context"],
                        p["queries"],
                    ),
                )
            )
            groups[key].append(row)
            pair_count += 1
            classifications[p["resource"] + "|" + metric["classification"]] += 1
            if (
                p["kind"] == "binding"
                and p["comparison"] == "model_gate/legacy155"
                and p["resource"] == "fixed_logical"
            ):
                binding_horizon.append(row)
            if p["context"] == "trained_epoch" and p["comparison"] in (
                "M/F",
                "G/F",
                "T/G",
                "T/B",
            ):
                epoch.append(row)
        need(observed_ids == set(expected[name]), "cost pair coverage mismatch")
    need(
        pair_count == expected_total
        and parity_equal_count == results["fixed_logical_equal_contrasts"],
        "cost pair count/parity aggregate mismatch",
    )
    upstream_violations = results["fixed_logical_parity_violations"]
    need(
        len(upstream_violations) == len(set(upstream_violations))
        and set(parity_violations) == set(upstream_violations),
        "cost parity violations disagree with results",
    )
    summaries = {
        k: {
            "pairs": len(rows),
            "log2_cpu_ratio": macro(rows, "log2_cpu_ratio"),
            "whole_cpu_saving_ns": macro(rows, "whole_cpu_saving_ns"),
            "physical_calls_saved": macro(rows, "physical_calls_saved"),
            "cpu_saving_ns_per_query": macro(rows, "cpu_saving_ns_per_query"),
            "fixed_logical_parity_violations": [
                r["id"]
                for r in rows
                if r["resource"] == "fixed_logical" and not r["fixed_logical_parity"]
            ],
            "raw_measurement_ids": [r["id"] for r in rows],
        }
        for k, rows in groups.items()
    }
    horizon = {}
    for n in sorted({r["queries"] for r in binding_horizon}):
        rows = [r for r in binding_horizon if r["queries"] == n]
        saving = macro(rows, "whole_cpu_saving_ns")
        ratio = macro(rows, "log2_cpu_ratio")
        missing_lanes = sorted(set(declared_lanes) - {r["lane"] for r in rows})
        violations = [r["id"] for r in rows if not r["fixed_logical_parity"]]
        population_complete = (
            not missing_lanes
            and not saving["missing_families"]
            and {(r["lane"], r["window"]) for r in rows}
            == {(lane, w) for lane in declared_lanes for w in range(windows)}
        )
        eligible = population_complete and not violations
        horizon[str(n)] = {
            "whole_cpu_saving_ns": saving,
            "log2_cpu_ratio": ratio,
            "raw_measurement_ids": [r["id"] for r in rows],
            "conditional_fixed_logical_eligible": eligible,
            "population_complete": population_complete,
            "missing_declared_lanes": missing_lanes,
            "fixed_logical_parity_violations": violations,
            "conditional_whole_cpu_saving_ns": saving if eligible else None,
            "status": "eligible_complete_fixed_logical_parity"
            if eligible
            else "unresolved_fixed_logical_parity"
            if violations
            else "unresolved_population_coverage",
        }
    eligible_lengths = [
        int(n) for n, v in horizon.items() if v["conditional_fixed_logical_eligible"]
    ]
    observed = (
        [
            n
            for n in eligible_lengths
            if horizon[str(n)]["whole_cpu_saving_ns"]["macro"] > 0
        ]
        if eligible_lengths
        else None
    )
    all_eligible = bool(horizon) and len(eligible_lengths) == len(horizon)
    horizon_eligibility = {
        "status": "all_declared_lengths_eligible"
        if all_eligible
        else "pending_no_binding_observations"
        if not horizon
        else "partial_or_unresolved_conditional_evidence",
        "declared_lengths": [int(n) for n in horizon],
        "eligible_lengths": eligible_lengths,
        "all_declared_lengths_eligible": all_eligible,
        "condition": "Complete declared lane/window/family population and upstream fixed-logical policy/chosen/value/model/work parity. No selective deletion or renormalization of failed pairs.",
    }
    return {
        "status": "observed_complete_session_diagnostics",
        "results_source": results_identity,
        "pair_sources": pair_sources,
        "raw_cost_sources": sources,
        "windows": windows,
        "cost_cells": len(lookup),
        "paired_contrasts": pair_count,
        "tradeoff_counts": dict(classifications),
        "group_statistics": summaries,
        "pair_population": {
            "expected_by_file": {k: len(v) for k, v in expected.items()},
            "unique_pairs": len(seen),
            "production_population_contract": production_population,
            "declared_lanes": declared_lanes,
        },
        "pair_source_binding_scope": "Pair file bytes are hashed here, not hash-pinned by RESULTS. Their exact comparison population, labels and raw SHA/path references are reconciled against RESULTS-bound raw cells; CPU and work are recomputed from those cells.",
        "binding_horizon": horizon,
        "binding_horizon_eligibility": horizon_eligibility,
        "observed_positive_saving_lengths": observed,
        "observed_minimum_positive_length": min(observed) if observed else None,
        "break_even_scope": "Positive lengths require complete fixed-logical parity-eligible populations; unconditional CPU observations remain visible. No eligible observation is unknown, not an observed failure. No monotonicity, future payback or sampling confidence claim. R02 diagnostics earn no duplicate credit.",
        "trace_exposure_by_context": {
            k: {field: stats(v) for field, v in values.items()}
            for k, values in trace.items()
        },
        "query_counts": dict(query_counts),
        "binding_event_counts": dict(binding_counts),
        "memory_staleness_observations": {k: stats(v) for k, v in memory.items()},
        "epoch_rows": epoch,
        "nested_timers_added_to_cpu": False,
        "new_performance_credit": False,
        "parity_source": "Analyzer query-equality claims are reused, internally checked and reconciled with RESULTS parity counts/violation IDs. Mutation recomputes whole CPU and logical/physical sums, but does not independently replay policy/chosen/value/model equality from raw queries.",
    }


def gate_diagnostics(results, expected_pairs=1840):
    gate_sources = results["gates"]["models"]
    gates = {}
    for label in ("G", "T", "B"):
        a, identity = bound_read(gate_sources[label]["artifact"])
        validate_gate(a, label)
        gates[label] = a
    rows = []
    inactive = []
    coordinates = defaultdict(list)
    source_pairs = {}
    for sid, source in sorted(results["gates"]["acquisition_pairs"].items()):
        pair, identity = bound_read(source)
        source_pairs[sid] = identity
        need(
            pair["spec"]["id"] == sid
            and pair["status"] == "completed"
            and pair["failure"] is None,
            "gate pair source",
        )
        f, m = pair["arms"]["F"], pair["arms"]["M"]
        cf, cm = f["final_search"]["controller156"], m["final_search"]["controller156"]
        need(
            f["state_keys"] == m["state_keys"]
            and cf["controller_query_index"] == cm["controller_query_index"],
            "gate logical control identity",
        )
        if pair["active_training_row"] is False:
            need(
                pair["features"]
                is pair["memory_arm_features"]
                is pair["target_ms"]
                is None
                and f["final_search"]["stop_reason"]
                == m["final_search"]["stop_reason"]
                == "native_terminal",
                "gate terminal exclusion",
            )
            inactive.append(
                {
                    "id": sid,
                    "spec": pair["spec"],
                    "reason": pair["exclusion_reason"],
                    "raw": identity,
                }
            )
            continue
        need(pair["active_training_row"] is True, "gate unknown training-row status")
        x, y = pair["features"], pair["memory_arm_features"]
        need(
            x == cf["feature_vector_used"] and y == cm["feature_vector_used"],
            "gate original predecision vectors changed",
        )
        need(
            pair["target_ms"]
            == (
                f["final_search"]["operation_process_cpu_ns"]
                - m["final_search"]["operation_process_cpu_ns"]
            )
            / 1e6,
            "gate operation target scope",
        )
        need(
            pair["full_pair_cpu_difference_ms"]
            == (f["allin_cpu_ns"] - m["allin_cpu_ns"]) / 1e6,
            "gate complete pair cost scope",
        )
        need(
            max(abs(a - b) for a, b in zip(x, y))
            == pair["feature_max_abs_pair_difference"],
            "gate feature delta mismatch",
        )
        for i, name in enumerate(FEATURES):
            coordinates[name].append(abs(x[i] - y[i]))
        rows.append(
            {
                "id": sid,
                "spec": pair["spec"],
                "raw": identity,
                "features_F": x,
                "features_M": y,
                "target_ms": pair["target_ms"],
                "full_pair_cpu_difference_ms": pair["full_pair_cpu_difference_ms"],
                "gates": {
                    label: pair_sensitivity(a, x, y, label)
                    for label, a in gates.items()
                },
            }
        )
    need(len(source_pairs) == expected_pairs, "gate diagnostic pair coverage")
    statistics_by_gate = {
        label: {
            "raw_route_flips": sum(r["gates"][label]["raw_route_flip"] for r in rows),
            "strict_pair_stability_conditions": sum(
                r["gates"][label]["strict_stability_condition"] for r in rows
            ),
            "nominal_real_margin_conditions": sum(
                r["gates"][label]["nominal_real_margin_condition"] for r in rows
            ),
            "floating_boundary_unresolved": sum(
                r["gates"][label]["floating_boundary_unresolved"] for r in rows
            ),
            "effective_nonzero_pairs": sum(
                r["gates"][label]["feature_linf_difference"] > 0 for r in rows
            ),
            "score_change_ms": stats(
                r["gates"][label]["abs_score_change_ms"] for r in rows
            ),
            "margin_ms": stats(
                r["gates"][label]["strict_pair_margin_ms"] for r in rows
            ),
        }
        for label in gates
    }
    return {
        "status": "observed_frozen_gate_pair_diagnostics",
        "planned_pairs": len(source_pairs),
        "active_pairs": len(rows),
        "terminal_pairs": len(inactive),
        "frozen_gates": gate_sources,
        "raw_acquisition_pairs": source_pairs,
        "feature_names": list(FEATURES),
        "feature_coordinate_abs_difference": {
            k: stats(v) for k, v in coordinates.items()
        },
        "statistics_by_gate": statistics_by_gate,
        "rows": rows,
        "terminal_controls": inactive,
        "interpretation": "Offline application of three already frozen gates to both actual forced-control observations. This is neither a live T/G route counterfactual nor equal hardware/timing-state identity.",
        "no_new_training_label_or_fit": True,
        "no_threshold_or_trace_change": True,
        "new_performance_credit": False,
    }


def head_diagnostics(results, expected_fits_per_arm=46, expected_steps=48, n_rows=16):
    checks = results["training"]["original_gradient_verification"]["checks"]
    rows = []
    inputs = []
    fits = {}
    counts = defaultdict(Counter)
    reasons = defaultdict(Counter)
    for check in checks:
        label = check["arm"]
        if label not in ("P", "Q"):
            continue
        raw = check["raw"]
        fit, fitid = bound_read(raw["fit"])
        ledger, ledgerid = bound_read(raw["acceptance"])
        need(
            check["context_reconciliation"]["status"] == "reconciled"
            and check["raw_array_reconciliation"]["status"] == "raw_arrays_reconciled",
            "upstream original gradient reconciliation absent",
        )
        need(
            check["raw_array_reconciliation"]["archive_sha256"]
            == raw["gradient_archive"]["sha256"]
            == fit["gradient_archive"]["sha256"],
            "gradient archive source not joined",
        )
        need(
            fit["acceptance_ledger"]["sha256"] == ledgerid["sha256"]
            and fit["status"] == "completed"
            and fit["arm"] == label,
            "head fit/ledger source",
        )
        need(
            ledger["schema"] == "origin156_P_acceptance/v1"
            and ledger["mode"] == label
            and ledger["heldout_used"] is False
            and ledger["comparator"] == "current_arm_post_base_SGD_theta_B",
            "head local comparator",
        )
        attempts = ledger["attempts"]
        need(
            len(attempts) == expected_steps
            and [r["step"] for r in attempts] == list(range(1, expected_steps + 1)),
            "head attempt population",
        )
        if label == "Q":
            need(
                fit["execution_counts"]["cached_hidden_rows"] == n_rows * expected_steps
                and fit["extra_head_gradient_calls"] == 0,
                "Q snapshot cadence or autograd arm drift",
            )
        lane, seed = check["lane"], check["seed"]
        need((lane, seed, label) not in fits, "duplicated fit diagnostic")
        fits[lane, seed, label] = fit
        snapshot_ids = []
        inputs.append(
            {
                "lane": lane,
                "seed": seed,
                "arm": label,
                "fit": fitid,
                "acceptance": ledgerid,
                "original_gradient_archive_reference": raw["gradient_archive"],
                "original_gradient_archive_rehashed_here": False,
                "archive_readback_source": check["raw_array_reconciliation"],
                "source_identities": fit["source_identities"],
            }
        )
        for r in attempts:
            out = {
                "lane": lane,
                "seed": seed,
                "arm": label,
                "step": r["step"],
                "accepted": r["accepted"],
                "reason": r["reason"],
                "beta": r.get("beta"),
                "gamma": r.get("gamma"),
                "step_size": r.get("step_size"),
                "analytic_accepted": r.get("analytic_accepted"),
                "affine_base_slope": r.get("a"),
                "true_hinge_right_derivative": r.get("b"),
                "before": r["before"],
                "after": r["after"],
                "baseline_sha256": r["baseline_sha256"],
                "candidate_sha256": r.get("candidate_sha256"),
                "loaded_nonpolicy_bytes_equal": r.get("loaded_nonpolicy_bytes_equal"),
                "fallback_bytes_equal": r.get("fallback_bytes_equal"),
                "ledger": ledgerid,
                "ledger_pointer": "/attempts/" + str(r["step"] - 1),
            }
            values = (
                r.get("base_gradient_l2"),
                r.get("hinge_gradient_l2"),
                r.get("gradient_inner_product"),
                r.get("gamma"),
            )
            if all(finite(v) for v in values):
                g = geometry(values[0] ** 2, values[1] ** 2, values[2], values[3])
                out["geometry"] = g
                if g["available"]:
                    need(
                        finite(r.get("beta"))
                        and math.isclose(
                            g["beta"], r["beta"], rel_tol=1e-10, abs_tol=1e-11
                        ),
                        "recorded head beta/geometry mismatch",
                    )
                    counts[label]["geometry_available"] += 1
                    counts[label]["negative_alignment"] += int(g["negative_alignment"])
                    if finite(r.get("b")):
                        out["selected_vs_true_hinge_difference"] = (
                            r["b"] - g["hinge_selected_derivative"]
                        )
                        counts[label]["selected_vs_true_descent_disagree"] += int(
                            (r["b"] < 0) != g["selected_hinge_descent"]
                        )
            else:
                out["geometry"] = {
                    "available": False,
                    "reason": "early_exit_before_finite_gradient_scalars",
                }
            if r["accepted"]:
                before, after = r["before"], r["after"]
                need(
                    after["base"] <= before["base"]
                    and after["hinge"] <= before["hinge"]
                    and after["mse"] == before["mse"]
                    and r["nonpolicy_bytes_equal"] is True
                    and r["serialization_bytes_equal"] is True,
                    "accepted head loses local guard",
                )
                if label == "Q":
                    need(
                        r["loaded_nonpolicy_bytes_equal"] is True,
                        "accepted Q lost loaded snapshot equality",
                    )
            else:
                need(
                    r["fallback_bytes_equal"] is True,
                    "declined head lost own post-base bytes",
                )
            if label == "Q":
                snapshot_ids.append(r["hidden_snapshot_sha256"])
            counts[label]["attempts"] += 1
            counts[label]["accepted"] += int(r["accepted"])
            counts[label]["rejected"] += int(not r["accepted"])
            counts[label]["analytic_accepted"] += int(
                r.get("analytic_accepted") is True
            )
            counts[label]["accepted_byte_changed"] += int(
                r["accepted"] and r.get("candidate_bytes_equal_baseline") is False
            )
            reasons[label][r["reason"]] += 1
            rows.append(out)
        counts[label]["repeated_snapshot_digest_observations"] += len(
            snapshot_ids
        ) - len(set(snapshot_ids))
    need(
        all(
            sum(k[2] == label for k in fits) == expected_fits_per_arm
            for label in ("P", "Q")
        ),
        "head fit coverage",
    )
    pairs = []
    for lane, seed, label in sorted(fits):
        if label != "Q":
            continue
        a, b = fits[lane, seed, "Q"], fits[lane, seed, "P"]
        need(
            a["initial_sha256"] == b["initial_sha256"]
            and a["teacher_sha256"] == b["teacher_sha256"],
            "Q/P init or teacher differs",
        )
        pairs.append(
            {
                "lane": lane,
                "seed": seed,
                "comparison": "Q/P",
                "train_cpu_ratio": a["train_cpu_ns"] / b["train_cpu_ns"],
                "log2_train_cpu_ratio": math.log2(
                    a["train_cpu_ns"] / b["train_cpu_ns"]
                ),
                "Q_accepted": a["manual_corrections_accepted"],
                "P_accepted": b["manual_corrections_accepted"],
                "same_final_bytes": a["final_sha256"] == b["final_sha256"],
            }
        )
    return {
        "status": "observed_P_Q_local_geometry",
        "fits_per_arm": expected_fits_per_arm,
        "counts": {k: dict(v) for k, v in counts.items()},
        "reasons": {k: dict(v) for k, v in reasons.items()},
        "statistics": {
            label: {
                field: stats(
                    r[field] for r in rows if r["arm"] == label and finite(r.get(field))
                )
                for field in (
                    "beta",
                    "gamma",
                    "step_size",
                    "true_hinge_right_derivative",
                    "affine_base_slope",
                )
            }
            for label in ("P", "Q")
        },
        "fit_sources": inputs,
        "rows": rows,
        "matched_fit_pairs": pairs,
        "Q_over_P_train_cpu_log2": macro(pairs, "log2_train_cpu_ratio"),
        "comparator": "each arm own current post-base SGD, not equality of independently evolved P/Q trajectories",
        "snapshot_scope": "Q captures H/value each attempted step and checks loaded nonpolicy bytes. Repeated H digests can reflect unchanged activations and are not diagnosed as stale merely by equality.",
        "heldout_used_for_proposals": False,
        "new_performance_credit": False,
    }


def prospective_parameters(cost, gate, head):
    """Deterministic future design recipes using training/mechanism data only."""
    observed = cost.get("status") == "observed_complete_session_diagnostics"
    flags = {
        "observed_cost_available": observed,
        "binding_observed_positive_lengths": cost.get(
            "observed_positive_saving_lengths"
        ),
        "binding_horizon_eligibility": cost.get("binding_horizon_eligibility"),
        "physical_savings_without_cpu_gain": sum(
            v
            for k, v in cost.get("tradeoff_counts", {}).items()
            if k.endswith("|fewer_evaluations_without_complete_cpu_gain")
        )
        if observed
        else None,
        "T_offline_pair_route_flips": gate.get("statistics_by_gate", {})
        .get("T", {})
        .get("raw_route_flips"),
        "Q_local_acceptance": head.get("counts", {}).get("Q", {}).get("accepted"),
        "Q_rejection_reasons": head.get("reasons", {}).get("Q"),
        "Q_over_P_training_cpu_log2": head.get("Q_over_P_train_cpu_log2", {}).get(
            "macro"
        ),
        "Q_selected_vs_true_descent_disagreements": head.get("counts", {})
        .get("Q", {})
        .get("selected_vs_true_descent_disagree"),
    }
    epoch = [
        v["log2_cpu_ratio"]["macro"]
        for k, v in cost.get("group_statistics", {}).items()
        if "|fixed_logical|trained_epoch|" in k
        and v["log2_cpu_ratio"]["macro"] is not None
    ]
    flags["epoch_fixed_logical_worst_observed_log2_cpu_ratio"] = (
        max(epoch) if epoch else None
    )
    common = {
        "execution_status": "not_executed_prospective_recipe",
        "new_performance_credit": False,
        "current_model_or_contract_changed": False,
        "requires_new_frozen_plan_and_output_run": True,
        "heldout_used_to_select_parameters": False,
    }
    definitions = [
        (
            "M156-P01",
            "immutable_binding",
            "existing_api_future_contract",
            {
                "kind": "binding",
                "context": "repeat_root",
                "query_lengths": [64, 128],
                "resources": ["fixed_logical", "cpu"],
                "binding_scopes": ["legacy155", "model_gate"],
                "arms": ["G"],
                "cap": 16,
            },
            "Extend the paid episode length beyond measured1/2/8/32 to test residual-aware amortization; inspect all lengths, not a presumed universal break-even.",
            "Both windows and complete lifetimes; no model/policy/work parity substitution under CPU adaptation.",
        ),
        (
            "M156-P02",
            "immutable_binding",
            "existing_api_future_contract",
            {
                "kind": "binding",
                "context": "repeat_root",
                "query_lengths": [1, 2, 8, 32],
                "resources": ["fixed_logical", "cpu"],
                "binding_scopes": ["legacy155", "gate", "model", "model_gate"],
                "arms": ["G"],
                "cap": 16,
            },
            "Replicate the full factorial on a fresh declared root panel to localize binding overhead independently of physical forward savings.",
            "Use new roots/run/context; observed156 windows are not a new independent trial.",
        ),
        (
            "M156-P03",
            "epoch_retention",
            "existing_api_future_contract",
            {
                "kind": "main",
                "context": "trained_epoch",
                "query_lengths": [2, 8, 32],
                "resources": ["fixed_logical", "cpu"],
                "arms": ["F", "M", "G", "T", "B"],
                "cap": 16,
            },
            "Test the measured epoch invalidation boundary over longer episodes while retaining fresh live statistics and current evaluator identity.",
            "No old-epoch evaluator output or visits may be imported; a future contract must explicitly permit these additional lengths.",
        ),
        (
            "M156-P04",
            "past_pair_gate",
            "requires_source_and_contract_change",
            {
                "trace_decay_pairs": [[0.25, 0.75], [0.5, 0.9], [0.75, 0.975]],
                "feature_pairs": [[4, 5], [7, 9]],
                "input_lag": 1,
                "parameter_count": 113,
                "include_blind": True,
            },
            "Use actual lag exposure and fixed-gate pair sensitivity to motivate a declared trace-timescale grid, keeping causal order and the113-parameter/blind comparison.",
            "Native/artifact validation currently freezes .5/.9; other decays require implementation parity and new actual training before use.",
        ),
        (
            "M156-P05",
            "guarded_cached_Q",
            "requires_source_and_contract_change",
            {
                "gamma_grid": [0.0, 0.01, 0.05, 0.1],
                "sigma": 0.5,
                "primary_sgd_lr": 0.08,
                "primary_steps": 48,
                "candidate_cast": "serialized_float32",
                "comparator": "own_current_post_base",
            },
            "Use observed beta, orthogonal energy and rejection reasons to test the cost of the imposed base-descent margin on new training roots.",
            "Keep the independent hinge right derivative and actual serialized loss guard. No current fit or heldout-selected checkpoint is changed.",
        ),
        (
            "M156-P06",
            "guarded_cached_Q",
            "requires_source_and_contract_change",
            {
                "head_geometry_providers": [
                    "current_direct_head",
                    "sample_residual_Gram",
                ],
                "hidden_width": 32,
                "preserve_general_mask_jacobian": True,
                "preserve_actual_expression_ties": True,
            },
            "Compare direct head arithmetic with the derived sample-Gram geometry where actual Q/P CPU and action dimension suggest useful savings.",
            "Any arithmetic reorder is a separate roundoff arm with actual-update/guard tests and full gradient provenance; no algebraic equality implies byte equality.",
        ),
        (
            "M156-P07",
            "guarded_cached_Q",
            "requires_source_and_contract_change",
            {
                "inactive_row_certificate": ["none", "whole_segment_endpoints"],
                "retain_full_candidate_guard": True,
                "skip_uncertified_rows": False,
            },
            "Investigate the reserved whole-segment inactive-hinge certificate using measured rejection/tie behavior as motivation.",
            "An endpoint-only claim across a changing best envelope is invalid; prove each segment and retain full serialized fallback.",
        ),
        (
            "M156-P08",
            "conditional_long_memory",
            "requires_source_and_contract_change",
            {
                "write_policy": ["current_exact_store", "costed_conditional_write"],
                "revival_period_candidates": [8, 16, 32],
                "identity": "complete_rule_history_evaluator_contract",
            },
            "Retain failed retention/audit components as a future paid long-memory write and retrieval experiment informed by measured epoch/horizon burden.",
            "New retention policy and exposure contract need implementation and complete cost. No entire historical pruning/branch-merging algorithm is declared implemented.",
        ),
    ]
    rows = [
        {
            **common,
            "id": sid,
            "component": component,
            "implementation_requirement": requirement,
            "parameters": parameters,
            "motivation": why,
            "acceptance_boundary": guard,
            "observed_mechanism_flags": copy.deepcopy(flags),
            "evidence_status": "observed_mechanism_motivated_proposal"
            if observed
            else "pending_actual_mechanism_evidence",
        }
        for sid, component, requirement, parameters, why, guard in definitions
    ]
    criteria = {
        "M156-P01": not flags["binding_observed_positive_lengths"]
        if observed
        and cost.get("binding_horizon_eligibility", {}).get(
            "all_declared_lengths_eligible"
        )
        is True
        else None,
        "M156-P02": flags["physical_savings_without_cpu_gain"] > 0
        if observed
        else None,
        "M156-P03": max(epoch) > 0 if epoch else None,
        "M156-P04": flags["T_offline_pair_route_flips"] > 0
        if flags["T_offline_pair_route_flips"] is not None
        else None,
        "M156-P05": (flags["Q_selected_vs_true_descent_disagreements"] or 0) > 0
        or flags["Q_local_acceptance"] == 0
        if observed
        else None,
        "M156-P06": flags["Q_over_P_training_cpu_log2"] >= 0
        if flags["Q_over_P_training_cpu_log2"] is not None
        else None,
        "M156-P07": any(
            "hinge" in k and v > 0
            for k, v in (flags["Q_rejection_reasons"] or {}).items()
        )
        if observed
        else None,
        "M156-P08": flags["physical_savings_without_cpu_gain"] > 0
        if observed
        else None,
    }
    for row in rows:
        criterion = criteria[row["id"]]
        row["evidence_status"] = (
            "pending_actual_mechanism_evidence"
            if criterion is None
            else "observed_mechanism_motivated_proposal"
        )
        row["observed_mechanism_followup_trigger"] = criterion
        row["followup_triage"] = (
            "pending_measurements"
            if criterion is None
            else "prioritize_mechanism_test"
            if criterion
            else "retain_control_or_reserve"
        )
        row["triage_scope"] = (
            "Planning label from declared cost/training mechanism diagnostics only; not a proposal weight, performance credit, parameter optimum or heldout selection."
        )
    return {
        "schema": "origin156_prospective_parameter_table/v1",
        "rows": rows,
        "observed_mechanism_flags": flags,
        "selection_scope": "Parameters are a disclosed future grid. This module neither ranks by heldout outcome nor selects a present model/threshold/trace/optimizer.",
        "separate_cognitive_recipes": "All retained model/entropy/proof/audit recipes remain in the context catalog; no CTM/CMM/plastic/SNN implementation or experiment is asserted.",
    }


def expand_executable_probes(table, lanes):
    """Emit concrete cost_one cell arguments; never call the driver or execute."""
    need(len(lanes) == len(set(lanes)) and lanes, "future lane list invalid")
    out = []
    for proposal in table["rows"]:
        if proposal["implementation_requirement"] != "existing_api_future_contract":
            continue
        p = proposal["parameters"]
        need(p["kind"] in ("binding", "main"), "unknown future executable kind")
        for window in (0, 1):
            for lane in lanes:
                family(lane)
                for n in p["query_lengths"]:
                    need(type(n) is int and n > 0, "future episode length")
                    for resource in p["resources"]:
                        need(resource in ("fixed_logical", "cpu"), "future resource")
                        for label in p.get("binding_scopes", p["arms"]):
                            arm = "G" if p["kind"] == "binding" else label
                            cell = {
                                "kind": p["kind"],
                                "lane": lane,
                                "context": p["context"],
                                "queries": n,
                                "cap": p["cap"],
                                "resource": resource,
                                "arm": arm,
                                "window": window,
                                "id": f"future-{proposal['id']}-w{window}-{lane}-n{n}-{resource}-{label}",
                            }
                            if p["kind"] == "binding":
                                cell["binding_scope"] = label
                            out.append(
                                {
                                    "proposal_id": proposal["id"],
                                    "consumer": "research156.cost_one(cell)",
                                    "cell": cell,
                                    "executed": False,
                                    "requires_new_frozen_plan_and_output_run": True,
                                    "reuse_current_campaign_outputs": False,
                                }
                            )
    need(len({r["cell"]["id"] for r in out}) == len(out), "future probe id collision")
    return {
        "schema": "origin156_future_cost_probe_arguments/v1",
        "status": "not_executed",
        "rows": out,
        "boundary": "These are concrete existing-API arguments for a separately authorized/frozen future run; current release/spec coverage does not authorize calling them now.",
    }


def build_report(
    recovery,
    parent_mutation,
    harness,
    phase,
    *,
    results=None,
    final=False,
    expected_historic=1051,
    expected_parent=20,
    expected_current=CURRENT_IDS,
):
    catalog = build_catalog(
        recovery,
        parent_mutation,
        harness,
        final=final,
        expected_historic=expected_historic,
        expected_parent=expected_parent,
        expected_current=expected_current,
    )
    report = {
        "schema": SCHEMA,
        "phase": phase,
        "source": {
            "path": str(Path(__file__).resolve()),
            "sha256": digest(Path(__file__).read_bytes()),
        },
        "catalog": catalog,
        "historical_statuses_preserved": True,
        "all_historical_algorithms_rerun": False,
        "new_performance_credit": False,
        "frozen_models_modified": False,
        "harness_weights_modified": False,
    }
    if phase == "prepare":
        need(results is None, "prepare must not consume scientific results")
        cost = {"status": "pending_actual_complete_cost_results"}
        gate = {"status": "pending_actual_frozen_gate_pairs"}
        head = {"status": "pending_actual_P_Q_ledgers"}
        lanes = []
    elif phase == "analyze":
        need(results is not None, "analyze requires source-bound RESULTS156")
        r, rid = read_input(results)
        need(
            r["schema"] == "origin156_reconciled_results/v1"
            and r["status"] == "reconciled_descriptive_pilot",
            "unknown156 analysis schema/status",
        )
        need(
            r["windows"] in (1, 2)
            and r["training"]["fits"] == 368
            and r["gates"]["fits"] == 3
            and r["native_game_total"] == 736,
            "internal science population incomplete",
        )
        report["results_source"] = rid
        report["scientific_context"] = {
            k: r[k]
            for k in (
                "plan_sha256",
                "binary_sha256",
                "panel_sha256",
                "scoring_sha256",
                "contract_sha256",
                "allocation_rules_sha256",
                "allocation_driver_sha256",
            )
        }
        cost = cost_diagnostics(r, rid, results)
        gate = gate_diagnostics(r)
        head = head_diagnostics(r)
        lanes = sorted({row["lane"] for row in head["matched_fit_pairs"]})
        need(
            len(lanes) == 23 and {family(l) for l in lanes} == set(FAMILIES),
            "heterogeneous diagnostic coverage",
        )
        report["coverage_context"] = {
            "campaign_coverage_complete": r["campaign_coverage_complete"],
            "external_status": r["external"]["status"],
            "native_game_outcome_status": "retained upstream with unknown-completion bounds; not used to select parameter proposals",
            "external_performance_credit": False,
            "final_current_catalog_complete": catalog[
                "final_context_coverage_complete"
            ],
        }
    else:
        raise ValueError("unknown phase")
    table = prospective_parameters(cost, gate, head)
    report.update(
        cost_mechanisms=cost,
        gate_feature_variation=gate,
        P_Q_geometry=head,
        prospective_parameters=table,
        future_probe_arguments=expand_executable_probes(table, lanes)
        if lanes
        else {
            "schema": "origin156_future_cost_probe_arguments/v1",
            "status": "pending_actual_lane_context",
            "rows": [],
        },
        interpretation="Exact retained component context plus diagnostics of already frozen executions. No independent experiments, historical success upgrade, heldout parameter selection or harness credit.",
    )
    return report


def markdown_report(r):
    c = r["catalog"]
    out = [
        "# Origin156 component mutation closure",
        "",
        f"Phase: `{r['phase']}`. Recovered contexts: {c['recovered_contexts']} ({c['historical_contexts']} historical + {c['final155_contexts']} final155); current stage snapshots: {c['current_stage_candidates']}/{c['expected_current_stage_candidates']}.",
        "",
        "Original payload identities, failure/status objects and source pointers remain separate from the new component recipes. These contexts are not independent trials, and no whole historical algorithm is declared rerun.",
        "",
        f"Missing current stages: {', '.join(c['missing_current_candidates']) or 'none'}. Final context coverage complete: {c['final_context_coverage_complete']}.",
        "",
        "## Retained payload coverage",
        "",
        f"Retained library objects: {c['retained_payload_objects']}. The complete library bytes and each canonical payload identity were checked.",
        "",
        "| Payload kind | Objects |",
        "|---|---:|",
    ]
    out += [f"| {kind} | {n} |" for kind, n in sorted(c["payload_kind_counts"].items())]
    out += ["", "| Historical resolution status | Contexts |", "|---|---:|"]
    out += [
        f"| {kind} | {n} |"
        for kind, n in sorted(c["payload_resolution_counts"].items())
    ]
    out += ["", "## Mechanism evidence", ""]
    if r["phase"] == "prepare":
        out += [
            "Actual cost, gate and P/Q mechanism receipts are pending. The parameter rows are prospective recipes and contain no invented empirical measurements."
        ]
    else:
        a, g, h = r["cost_mechanisms"], r["gate_feature_variation"], r["P_Q_geometry"]
        out += [
            f"Cost: {a['cost_cells']} complete cells across {a['windows']} repeated windows; {a['paired_contrasts']} unique, reconciled comparisons. Conditional binding horizon: {a['binding_horizon_eligibility']['status']}. Positive saving lengths among complete parity-eligible populations: {a['observed_positive_saving_lengths']} (None means no eligible observation). Unconditional whole-CPU observations remain in the JSON. These finite observations do not establish a monotone or future break-even threshold.",
            "",
            a["pair_source_binding_scope"] + " " + a["parity_source"],
            "",
            f"Gate: {g['planned_pairs']} source-bound acquisitions, {g['active_pairs']} active and {g['terminal_pairs']} terminal exclusions. Fixed G/T/B are evaluated offline on both observed vectors; this does not assert live-policy counterfactual identity.",
            "",
            f"Protected heads: {h['fits_per_arm']} actual fits per P/Q arm. P accepted {h['counts']['P'].get('accepted', 0)} and Q accepted {h['counts']['Q'].get('accepted', 0)} local corrections. Each comparator is its own post-base state, and no final-model or heldout superiority follows from these counts.",
            "",
            "Unknown game outcomes, aliases and external protocol status remain in the upstream source-bound report. They are not converted into parameter-selection labels.",
        ]
    out += [
        "",
        "## Prospective parameter table",
        "",
        "| ID | Component | Parameters | Implementation requirement |",
        "|---|---|---|---|",
    ]
    for p in r["prospective_parameters"]["rows"]:
        out.append(
            f"| {p['id']} | {p['component']} | `{json.dumps(p['parameters'], sort_keys=True)}` | {p['implementation_requirement']} |"
        )
    out += [
        "",
        "The JSON contains concrete future cost-cell arguments for proposals that the existing driver API can express. They require a separately frozen plan and output run. Other rows explicitly require source and contract changes. No argument is executed by this module.",
        "",
        "## Claim boundary",
        "",
        "Whole lifecycle CPU is compared with logical and physical work separately; nested timers are not summed. Two windows are repeated measurements. Selected head-gradient geometry is distinct from the hinge envelope right derivative and serialized float32 acceptance. Repeated hidden-snapshot hashes alone do not prove stale state. All source records and failure statuses are retained without improvement credit; only the separate harness updater owns allocation changes.",
        "",
    ]
    return "\n".join(out)


def write_reports(output_dir, report):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "MUTATION_CLOSE156.json": json.dumps(
            report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n",
        "MUTATION_CLOSE156.md": markdown_report(report),
        "FUTURE_PARAMETER_PROPOSALS156.json": json.dumps(
            report["prospective_parameters"],
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        "FUTURE_PROBE_ARGUMENTS156.json": json.dumps(
            report["future_probe_arguments"],
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
    }
    identities = {}
    for name, text in files.items():
        p = out / name
        tmp = p.with_name(p.name + ".partial")
        tmp.write_text(text)
        tmp.replace(p)
        identities[name] = {
            "path": str(p.resolve()),
            "sha256": digest(p.read_bytes()),
            "bytes": p.stat().st_size,
        }
    return identities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "analyze"))
    for flag in ("recovery", "parent-mutation", "harness", "output-dir"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--require-current-complete", action="store_true")
    args = parser.parse_args()
    r = build_report(
        args.recovery,
        args.parent_mutation,
        args.harness,
        args.phase,
        results=args.results,
        final=args.require_current_complete,
    )
    files = write_reports(args.output_dir, r)
    print(
        json.dumps(
            {
                "phase": r["phase"],
                "recovered_contexts": r["catalog"]["recovered_contexts"],
                "current_candidates": r["catalog"]["current_stage_candidates"],
                "pending_current": r["catalog"]["missing_current_candidates"],
                "final_catalog_complete": r["catalog"][
                    "final_context_coverage_complete"
                ],
                "new_performance_credit": False,
                "files": files,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
