"""Origin157 source-preserving mutation registry and empirical proposal update.

This is a research scheduler. Its weights are neither posterior probabilities
nor evidence that a historical algorithm has been rerun. Native gradient
diagnostics consume saved Rust inputs; they never retrain/select primary heads.
Run only after the campaign's controlled measurement windows are closed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time

FAMILIES = ("tictactoe", "chess", "go", "gomoku", "connect4", "hex")
NAMESPACES = ("cost", "learning", "strength")
EPSILON_GRID = (0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
FLOOR = 0.2
TRANSFER = 0.25
SCORE_CLIP = 0.25
DIRECT = {
    ("cost", "pc_vs_p_fit"): "N157-R01",
    ("cost", "q_vs_pc_fit"): "N157-R04",
    ("cost", "binding_selected_fixed_logical"): "N157-R06",
    ("cost", "binding_selected_cpu"): "N157-R06",
    ("cost", "shadow_costvar_vs_uniform"): "N157-C01",
    ("cost", "stream_vs_oneshot"): "N157-C08",
    ("learning", "m_vs_f_test"): "N157-R03",
    ("learning", "q_vs_pc_test"): "N157-R04",
    ("learning", "shadow_m_vs_f"): "N157-R03",
    ("learning", "shadow_costvar_vs_uniform"): "N157-C01",
    ("learning", "coreset_vs_full"): "N157-C10",
    ("learning", "teacher_route_vs_f"): "N157-C05",
    ("strength", "m_vs_f_native"): "N157-R03",
    ("strength", "q_vs_p_native"): "N157-R04",
}


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    os.replace(temporary, path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"immutable artifact conflict: {path}")
    else:
        write(path, value)


def stamp():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        time.perf_counter_ns(),
        time.process_time_ns(),
        child.ru_utime + child.ru_stime,
    )


def elapsed(before):
    after = stamp()
    own = after[1] - before[1]
    child = round((after[2] - before[2]) * 1e9)
    return {
        "wall_ns": after[0] - before[0],
        "self_cpu_ns": own,
        "waited_child_cpu_ns": child,
        "cpu_ns": own + child,
    }


def record(path):
    p = Path(path)
    return {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}


def finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def proposal(scores):
    if not scores:
        return {}
    largest = max(scores.values())
    exps = {k: math.exp(v - largest) for k, v in scores.items()}
    total = math.fsum(exps.values())
    return {k: FLOOR / len(scores) + (1 - FLOOR) * exps[k] / total for k in scores}


def correct_priors(harness):
    """Repair the documented R01--R06 initialization omission, not outcomes."""
    repairs = harness.setdefault("prior_repairs157", {})
    parents = harness["parent"]["candidates"]
    for cid, candidate in sorted(harness["candidates"].items()):
        lineage = [k for k in candidate.get("lineage", []) if k in parents]
        values = [parents[k].get("log_priority", 0.0) for k in lineage]
        expected = TRANSFER * math.fsum(values) / len(values) if values else 0.0
        initial = candidate.get("initial_log_priority")
        if initial is None:
            if cid not in {f"N157-R{i:02d}" for i in range(1, 7)}:
                raise ValueError(f"undocumented missing initial prior: {cid}")
            old = candidate.get("log_priority", 0.0)
            if old != 0 or candidate.get("empirical_events"):
                raise ValueError(
                    f"cannot silently repair a modified early prior: {cid}"
                )
            repairs[cid] = {
                "before_initial_log_priority": None,
                "before_log_priority": old,
                "after_initial_log_priority": expected,
                "lineage": lineage,
                "parent_values": values,
                "rule": ".25 * mean(parent lineage log_priority)",
                "classification": "initialization_repair_not_empirical_credit",
            }
            candidate["initial_log_priority"] = expected
        elif abs(initial - expected) > 1e-14:
            raise ValueError(f"lineage prior does not match its declared rule: {cid}")
        # The global field deliberately remains an exploratory lineage prior.
        # Outcomes live in separate unit- and namespace-specific distributions.
        candidate["log_priority"] = expected
    weights = proposal({k: v["log_priority"] for k, v in harness["candidates"].items()})
    for cid, p in weights.items():
        harness["candidates"][cid]["proposal_weight"] = p
    return repairs


def event_context(namespace, event):
    required = (
        "consumer",
        "comparison",
        "estimand",
        "evidence_id",
        "component_ids",
        "families",
        "macro",
        "credit_eligible",
        "unit",
        "lp_group",
    )
    missing = [key for key in required if key not in event]
    if missing:
        raise ValueError(f"analysis event missing {missing}")
    if event.get("namespace") != namespace:
        raise ValueError("analysis namespace mismatch")
    components = sorted(set(event["component_ids"]))
    if not components or any(
        not isinstance(x, str) or len(x) != 64 for x in components
    ):
        raise ValueError("source component hashes are required")
    return {
        "namespace": namespace,
        "consumer": event["consumer"],
        "comparison": event["comparison"],
        "estimand": event["estimand"],
        "unit": event["unit"],
        "lp_group": event["lp_group"],
        "component_ids": components,
    }


def panel_score(namespace, event):
    """Equal family weight; intervals bound the observed panel, not a population."""
    if set(event["families"]) != set(FAMILIES):
        raise ValueError("six family keys required even when a family is missing")
    fs = event["families"]
    complete = all(
        fs[f]["status"] == "observed"
        and all(finite(fs[f].get(k)) for k in ("gain", "lower", "upper"))
        for f in FAMILIES
    )
    if not complete:
        return {"score": 0.0, "reason": "missing_or_nonfinite_family", "panel": None}
    for f in FAMILIES:
        if not fs[f]["lower"] <= fs[f]["gain"] <= fs[f]["upper"]:
            raise ValueError(f"invalid finite panel bounds: {f}")
    panel = {
        key: math.fsum(fs[f][key] for f in FAMILIES) / len(FAMILIES)
        for key in ("gain", "lower", "upper")
    }
    # Recompute the macro from families. Never implicitly weight Go by its lanes.
    for key in panel:
        reported = event["macro"].get(key)
        if not finite(reported) or abs(reported - panel[key]) > 1e-10 * max(
            1.0, abs(reported)
        ):
            raise ValueError(
                f"analysis macro disagrees with equal-family aggregation: {key}"
            )
    if not event["credit_eligible"]:
        return {"score": 0.0, "reason": "analysis_credit_gate_closed", "panel": panel}
    if namespace == "strength":
        if panel["lower"] <= 0 <= panel["upper"]:
            return {
                "score": 0.0,
                "reason": "completion_interval_contains_zero",
                "panel": panel,
            }
        # Signed endpoint nearest zero, so unobserved completions cannot invent credit.
        raw = panel["lower"] if panel["lower"] > 0 else panel["upper"]
    else:
        raw = panel["gain"]
    return {
        "score": min(SCORE_CLIP, max(-SCORE_CLIP, raw)),
        "raw_score": raw,
        "reason": "finite_panel_exploration_heuristic",
        "panel": panel,
    }


def add_events(harness, analysis, analysis_identity, stage="C10"):
    ledger = harness.setdefault("evidence157", {})
    atoms = harness.setdefault("components157", {})
    deferred = harness.setdefault("deferred_evidence157", {})
    additions, duplicates = [], []
    for namespace in NAMESPACES:
        for key, event in sorted(analysis["namespaces"][namespace].items()):
            context = event_context(namespace, event)
            event_id = "empirical157:" + digest(context)
            measurement = {
                k: event[k]
                for k in ("families", "macro", "credit_eligible", "unit", "lp_group")
            }
            if event_id in ledger:
                if ledger[event_id]["measurement_sha256"] != digest(measurement):
                    raise ValueError(
                        "same raw semantic event has changed results; explicit correction required"
                    )
                duplicates.append(event_id)
                continue
            candidate = DIRECT.get((namespace, key))
            # Optional future consumers must be declared on the candidate itself.
            named = [
                cid
                for cid, item in harness["candidates"].items()
                if namespace + "/" + key in item.get("empirical_consumers", [])
            ]
            if len(named) > 1 or (
                named and candidate is not None and named[0] != candidate
            ):
                raise ValueError("one event may not boost multiple candidate relatives")
            candidate = named[0] if named else candidate
            score = panel_score(namespace, event)
            if event_id in deferred and deferred[event_id][
                "measurement_sha256"
            ] != digest(measurement):
                raise ValueError("deferred raw semantic event has changed results")
            if candidate is not None and candidate not in harness["candidates"]:
                pending = {
                    "event_id": event_id,
                    "key": key,
                    "candidate": candidate,
                    "context": context,
                    "analysis": analysis_identity,
                    "analysis_evidence_id": event["evidence_id"],
                    "measurement_sha256": digest(measurement),
                    "event": deepcopy(event),
                    "first_deferred_stage": stage,
                    "status": "deferred_until_candidate_registered",
                    "status_is_historical_at_record_creation": True,
                    "priority_update": {
                        "score": 0.0,
                        "reason": "candidate_not_yet_stage_admitted",
                    },
                    "component_atoms_claimed": False,
                    "independent_trial_claim": False,
                }
                # Preserve the original deferral. Registration in a later stage
                # admits this same event once, without claiming any atoms early.
                if event_id not in deferred:
                    deferred[event_id] = pending
                elif deferred[event_id]["candidate"] != candidate:
                    raise ValueError("deferred direct consumer mapping changed")
                continue
            if candidate is None:
                candidate = None
                score = {
                    **score,
                    "score": 0.0,
                    "reason": "no_registered_direct_consumer",
                }
            atom_context = {k: v for k, v in context.items() if k != "component_ids"}
            atom_ids = [
                digest({**atom_context, "component_id": component})
                for component in context["component_ids"]
            ]
            reused = sorted({atoms[a] for a in atom_ids if a in atoms})
            if reused:
                score = {
                    **score,
                    "score": 0.0,
                    "reason": "overlapping_semantic_components_require_incremental_analysis",
                }
            entry = {
                "event_id": event_id,
                "key": key,
                "candidate": candidate,
                "context": context,
                "analysis": event.get("supplemental_source", analysis_identity),
                "analysis_evidence_id": event["evidence_id"],
                "measurement_sha256": digest(measurement),
                "event": deepcopy(event),
                "priority_update": score,
                "overlapping_event_ids": reused,
                "stage_admitted": stage,
                "previously_deferred": event_id in deferred,
                "independent_trial_claim": False,
                "historical_candidate_rerun_implied": False,
            }
            ledger[event_id] = entry
            for atom_id in atom_ids:
                atoms.setdefault(atom_id, event_id)
            additions.append(event_id)
    return additions, duplicates


def namespace_weights(harness):
    buckets = defaultdict(list)
    for event_id, entry in sorted(harness["evidence157"].items()):
        namespace, unit = entry["context"]["namespace"], entry["context"]["unit"]
        buckets[(namespace, unit)].append((event_id, entry))
    result = {namespace: {} for namespace in NAMESPACES}
    for (namespace, unit), entries in sorted(buckets.items()):
        candidates = {}
        for cid, candidate in sorted(harness["candidates"].items()):
            relevant = [(eid, x) for eid, x in entries if x["candidate"] == cid]
            # Correlated contexts are averaged once, not added as independent trials.
            update = (
                math.fsum(x["priority_update"]["score"] for _, x in relevant)
                / len(relevant)
                if relevant
                else 0.0
            )
            prior = candidate["initial_log_priority"]
            candidates[cid] = {
                "initial_log_priority": prior,
                "empirical_score": update,
                "log_priority": prior + update,
                "event_ids": [eid for eid, _ in relevant],
                "aggregation": "fixed_equal_context_mean_not_independent_likelihoods",
            }
        weights = proposal(
            {cid: row["log_priority"] for cid, row in candidates.items()}
        )
        for cid, value in weights.items():
            candidates[cid]["proposal_weight"] = value
        result[namespace][unit] = {
            "unit": unit,
            "candidates": candidates,
            "family_weight": 1 / len(FAMILIES),
            "exploration_floor_total": FLOOR,
            "score_rule": "clip(equal-family finite-panel gain, -.25, .25); strength nearest-zero bound",
            "no_cross_unit_aggregation": True,
        }
    for cid, candidate in harness["candidates"].items():
        candidate["empirical_events"] = [
            key
            for key, value in sorted(harness["evidence157"].items())
            if value["candidate"] == cid
        ]
        candidate["namespace_priorities"] = {
            namespace: {
                unit: group["candidates"][cid] for unit, group in groups.items()
            }
            for namespace, groups in result.items()
        }
    return result


def current_consumer_records(harness):
    return [
        {
            "consumer": x["context"]["consumer"],
            "event_id": key,
            "candidate": x["candidate"],
            "namespace": x["context"]["namespace"],
            "priority_score": x["priority_update"]["score"],
            "scope": "named current consumer only; no execution or success transfer to historical registry entries",
        }
        for key, x in sorted(harness["evidence157"].items())
    ]


def _grid_simplex(k, steps=40):
    def rec(left, count, prefix):
        if count == 1:
            yield prefix + [left / steps]
        else:
            for i in range(left + 1):
                yield from rec(left - i, count - 1, prefix + [i / steps])

    yield from rec(steps, k, [])


def solve_robust(lower, columns, families, force_grid=False):
    """Finite-panel J9, with a zero baseline. No future-gain confidence claim."""
    import numpy as np

    matrix = np.asarray(lower, dtype=float)
    if matrix.shape != (len(families), len(columns)) or not np.isfinite(matrix).all():
        raise ValueError("robust LP needs a finite family-by-policy matrix")
    if not np.all(matrix[:, 0] == 0):
        raise ValueError("column zero must be the same-workload zero-gain baseline")
    try:
        if force_grid:
            raise ImportError
        from scipy.optimize import linprog

        c = np.zeros(len(columns) + 1)
        c[-1] = -1.0
        a = np.column_stack((-matrix, np.ones(len(families))))
        solution = linprog(
            c,
            A_ub=a,
            b_ub=np.zeros(len(families)),
            A_eq=np.array([[1.0] * len(columns) + [0.0]]),
            b_eq=[1.0],
            bounds=[(0.0, None)] * len(columns) + [(None, None)],
            method="highs",
        )
        if not solution.success:
            raise RuntimeError(f"robust LP failed: {solution.message}")
        x = solution.x[:-1]
        solver = {
            "method": "scipy.optimize.linprog/highs",
            "status": int(solution.status),
            "numerical_linear_program": True,
            "grid_approximation": False,
        }
    except ImportError:
        if len(columns) > 6:
            raise RuntimeError(
                "no scipy and too many policies for the declared deterministic grid"
            )
        best = None
        for trial in _grid_simplex(len(columns)):
            value = float(np.min(matrix @ np.array(trial)))
            if best is None or value > best[0]:
                best = (value, trial)
        x = np.array(best[1])
        solver = {
            "method": "deterministic_simplex_grid",
            "step": 1 / 40,
            "numerical_linear_program": False,
            "grid_approximation": True,
        }
    if abs(float(x.sum()) - 1) > 1e-8 or float(x.min()) < -1e-8:
        raise AssertionError("invalid robust distribution")
    x = np.maximum(x, 0)
    x /= x.sum()
    gains = matrix @ x
    if float(gains.min()) < -1e-8:
        raise AssertionError("zero baseline should prevent a negative robust optimum")
    mixed = (1 - FLOOR) * x + FLOOR / len(columns)
    return {
        "solver": solver,
        "columns": columns,
        "families": list(families),
        "weights": dict(zip(columns, x.tolist())),
        "worst_family_gain": float(gains.min()),
        "family_gains": dict(zip(families, gains.tolist())),
        "exploratory_weights": dict(zip(columns, mixed.tolist())),
        "exploratory_worst_family_gain": float(np.min(matrix @ mixed)),
        "exploratory_mixture_is_lp_optimum": False,
        "scope": "observed finite-panel lower-bound matrix; no population or future guarantee",
    }


def robust_groups(analysis, registered_candidates=()):
    groups = defaultdict(list)
    skipped = []
    for namespace in NAMESPACES:
        for key, event in sorted(analysis["namespaces"][namespace].items()):
            event_context(namespace, event)
            # Ineligible means workload/rule/identity assumptions did not hold.
            # A strength interval containing zero can still be a valid LP bound.
            group = event["lp_group"]
            if group is None or not event["credit_eligible"]:
                skipped.append(
                    {
                        "event": namespace + "/" + key,
                        "reason": "unmatched_or_ineligible_estimand",
                    }
                )
                continue
            fs = event["families"]
            if not all(
                fs[f]["status"] == "observed" and finite(fs[f].get("lower"))
                for f in FAMILIES
            ):
                skipped.append(
                    {"event": namespace + "/" + key, "reason": "missing_family_bound"}
                )
                continue
            group_key = canonical([namespace, event["unit"], group]).decode()
            groups[group_key].append((key, event))
    result = {}
    for group_key, events in sorted(groups.items()):
        group_namespace, group_unit, _ = json.loads(group_key)
        if group_namespace == "cost":
            meaning = (
                "expected per-choice log-cost gain; not minus log of arithmetic expected CPU"
                if "log" in group_unit
                else "linear mixture of cell-normalized relative CPU savings with the declared family/horizon weights; not a total arithmetic expected-CPU optimum"
            )
        else:
            meaning = (
                "linear mixture in the explicitly declared observed-panel utility unit"
            )
        columns = ["baseline_zero"] + [key for key, _ in events]
        lower = [
            [0.0] + [event["families"][f]["lower"] for _, event in events]
            for f in FAMILIES
        ]
        full = solve_robust(lower, columns, FAMILIES)
        sensitivities = {}
        for omitted in FAMILIES:
            keep = [i for i, f in enumerate(FAMILIES) if f != omitted]
            sub = solve_robust(
                [lower[i] for i in keep], columns, [FAMILIES[i] for i in keep]
            )
            sub["weight_l1_from_full"] = math.fsum(
                abs(sub["weights"][k] - full["weights"][k]) for k in columns
            )
            sub["omitted_family_gain"] = math.fsum(
                lower[FAMILIES.index(omitted)][j] * sub["weights"][key]
                for j, key in enumerate(columns)
            )
            sensitivities[omitted] = sub
        result[digest(json.loads(group_key))] = {
            "identity": json.loads(group_key),
            "lower_matrix": lower,
            "events": [event["evidence_id"] for _, event in events],
            "column_candidate_status": {
                key: {
                    "candidate": DIRECT.get((group_namespace, key)),
                    "registered_for_priority": DIRECT.get((group_namespace, key))
                    in registered_candidates,
                    "lp_column_does_not_admit_empirical_credit": True,
                }
                for key, _ in events
            },
            "full": full,
            "leave_one_family_out": sensitivities,
            "utility_interpretation": meaning,
            "arithmetic_expected_cpu_optimality_claim": False,
            "optimizer_uniqueness_proved": False,
            "weight_sensitivity_caveat": "L1 changes can also reflect tied optima; inspect achieved and omitted-family gains",
            "uncertainty": "rectangular finite completion bounds or observed points; not confidence intervals",
            "correlation": "shared raw cells retained; mixtures are policies, not independent experiments",
        }
    return {
        "schema": "origin157_family_robust_proposals/v1",
        "groups": result,
        "skipped": skipped,
    }


# Each operator is concrete and guarded. Route dispatch does not establish that
# arbitrary historical source is implemented, compatible, or successful.
OPERATORS = {
    "teacher_transfer": {
        "operator": "generate targets under a typed historical teacher component; normalize only in the separate frozen-head shadow; distill into the common fresh student and F deployment",
        "applicability": "component emits legal policy/value targets under the exact game/rule/model/history identity",
        "required_check": "F/M/G same-root paired targets; heldout reference CE; fixed final checkpoint; common deployment budget",
        "consumer": "research157.py teachers/fits and shadow157.py frozen-head transport",
    },
    "pc_cache": {
        "operator": "cache hidden activations and value only after each base transaction; rerun original masked policy autograd at each protected-head candidate",
        "applicability": "hidden/value parameters and inputs are unchanged inside this transaction, with no hidden stochastic state",
        "required_check": "snapshot invalidation after base step; exact P/PC gradient-stream and serialization parity",
        "consumer": "fit157.py PC branch",
    },
    "lifetime_gate": {
        "operator": "retain historical gate/model binding only over a causal declared horizon; compare accumulated saved cost against setup cost before binding",
        "applicability": "reuse identity and a known query horizon or validated survival lower envelope are available",
        "required_check": "window0 rule freeze; window1 matched-root parity and complete CPU; no future outcome leakage",
        "consumer": "research157.py binding factorial",
    },
    "variance_allocation": {
        "operator": "retain historical proposal scores only as a baseline; compute current per-root gradients, solve exact mean-subtracted cost-times-variance allocation, mix .2 uniform, use actual importance denominator",
        "applicability": "finite gradients, positive declared costs, known objective weights and all active proposals have nonzero sampling mass",
        "required_check": "Rust scalar-kappa contract; Gram reconstruction; exact importance correction; actual scoring/native overhead",
        "consumer": "allocation157.rs and shadow157.py sampled-head study",
    },
    "coreset": {
        "operator": "match the full current frozen-head gradient with a simplex-weighted four-atom subset; retain discarded component through measured residual epsilon and cumulative drift bound",
        "applicability": "full current gradients can be measured and charged on a fixed-feature head with a valid curvature bound",
        "required_check": "D_next <= rho D + eta epsilon; full-reference replay parity; direct legal-output margin",
        "consumer": "shadow157.py run_coreset",
    },
    "typed_guard": {
        "operator": "preserve rule/history/action/model identity as an executable precondition; permit reuse or symmetry transport only after a typed witness, otherwise take the original fresh path",
        "applicability": "component provides a decidable identity or transport obligation at the actual consumer boundary",
        "required_check": "rule variants, superko/history, action mapping, model digest and stale-cache rejection; no board-only alias",
        "consumer": "existing native identity guards plus candidate-specific future adapter",
    },
    "proof_to_shadow": {
        "operator": "extract one finite equation or invariant from the preserved payload and map its variables to recorded targets/gradients/costs; execute a separate bounded shadow before changing production",
        "applicability": "payload states a mathematical object whose assumptions can be checked against current inputs",
        "required_check": "assumptions, units, limits, independent numerical check and source-bound runtime witness",
        "consumer": "candidate-specific future adapter; no generic historical execution implied",
    },
}
ROUTES = {
    "symmetry": "typed_guard",
    "identity": "typed_guard",
    "audit": "typed_guard",
    "receipt": "typed_guard",
    "control": "typed_guard",
    "transaction": "pc_cache",
    "model": "pc_cache",
    "runtime": "lifetime_gate",
    "cost_gate": "lifetime_gate",
    "retention": "lifetime_gate",
    "demand": "lifetime_gate",
    "entropy": "teacher_transfer",
    "learning": "teacher_transfer",
    "incremental": "coreset",
    "risk": "variance_allocation",
    "proof": "proof_to_shadow",
}


def historical_registry(api):
    p156 = api.ROOT / "docs/research/quartz_origin156_amortized_memory_20261205"
    p155 = api.ROOT / "docs/research/quartz_origin155_causal_memory_20261205"
    p153 = api.ROOT / "docs/research/quartz_origin153_demand_memory_20261204"
    old_path = p156 / "RESURRECTION156.json"
    parent_path = p156 / "MATHHARNESS156.json"
    close_path = p155 / "MUTATION_CLOSE155.json"
    payload_path = p153 / "RESURRECTION153.json"
    old, parent, close, library = map(
        read, (old_path, parent_path, close_path, payload_path)
    )
    expected = close["catalog"]["payload_library"]["sha256"]
    if (
        sha(payload_path) != expected
        or sha(close_path) != old["parent_mutation_sha256"]
    ):
        raise ValueError("historical payload/closure source identity changed")
    payloads = library["source_payloads"]
    if len(payloads) != 791 or old["retained_payload_objects"] != 791:
        raise ValueError(
            "historical payload count changed; explicit lineage review required"
        )
    # Payload hash conventions include retained AST/source segments. Preserve
    # keys/values exactly; source file SHA is authoritative for all conventions.
    old_digest, parent_digest = sha(old_path), sha(parent_path)
    entries = []
    for i, item in enumerate(old["entries"]):
        route = item.get("component_mutation", {}).get("route", "no_route")
        operator_key = ROUTES.get(route, "proof_to_shadow")
        operator = {
            **OPERATORS[operator_key],
            "kind": operator_key,
            "classification_basis": "inherited_explicit_route"
            if route in ROUTES
            else "unclassified_payload_requires_manual_equation_mapping",
        }
        context_id = "origin157:inherited156:" + str(i)
        status_pointer = (
            "/inherited_context/original_status_failure_and_prior_fields"
            if "original_status_failure_and_prior_fields" in item
            else "/inherited_context/original_record"
            if "original_record" in item
            else "/inherited_context"
        )
        entries.append(
            {
                "context_id": context_id,
                "candidate_id": item["candidate_id"],
                "source": {
                    "path": str(old_path),
                    "sha256": old_digest,
                    "json_pointer": f"/entries/{i}",
                },
                "inherited_context": deepcopy(item),
                "mutation": operator,
                "inherited_failure_status_pointer": status_pointer,
                "historical_failure_status_upgraded": False,
                "status": "registry_generated_component_proposal",
                "whole_candidate_rerun": False,
                "individual_mutation_executed": False,
                "new_performance_credit": 0.0,
            }
        )
    for cid, item in sorted(parent["candidates"].items()):
        # Final156 contexts have no historical route; use explicit named lineage.
        operator_key = {
            "N156-R01": "lifetime_gate",
            "N156-R03": "teacher_transfer",
            "N156-R04": "variance_allocation",
            "N156-R07": "pc_cache",
            "N156-R08": "lifetime_gate",
            "N156-R09": "coreset",
        }.get(cid, "proof_to_shadow")
        entries.append(
            {
                "context_id": "origin157:final156:" + cid,
                "candidate_id": cid,
                "source": {
                    "path": str(parent_path),
                    "sha256": parent_digest,
                    "json_pointer": "/candidates/" + cid,
                },
                "inherited_context": deepcopy(item),
                "inherited_failure_status_pointer": "/inherited_context",
                "mutation": {
                    **OPERATORS[operator_key],
                    "kind": operator_key,
                    "classification_basis": "explicit_named_component_or_unclassified_equation_mapping",
                },
                "historical_failure_status_upgraded": False,
                "status": "registry_generated_component_proposal",
                "whole_candidate_rerun": False,
                "individual_mutation_executed": False,
                "new_performance_credit": 0.0,
            }
        )
    if (
        len(entries) != 1091
        or len(old["entries"]) != 1071
        or len(parent["candidates"]) != 20
    ):
        raise ValueError("historical context accounting changed")
    return {
        "schema": "origin157_source_preserving_mutations/v1",
        "sources": {
            name: record(path)
            for name, path in [
                ("resurrection156", old_path),
                ("harness156", parent_path),
                ("closure155", close_path),
                ("payload_library153", payload_path),
            ]
        },
        "history_preserved": True,
        "source_payloads": deepcopy(payloads),
        "retained_payload_objects": len(payloads),
        "contexts": len(entries),
        "context_accounting": {
            "inherited156": len(old["entries"]),
            "final156_candidates_added": len(parent["candidates"]),
        },
        "entries": entries,
        "operator_counts": dict(Counter(x["mutation"]["kind"] for x in entries)),
        "historical_individual_mutations_executed": 0,
        "all_historical_algorithms_rerun": False,
        "empirical_credit": False,
        "claims": "All retained payload values and failure-bearing contexts preserved. Dispatch produces guarded component proposals, not evidence of 1091 executions.",
    }


def _pareto(values):
    frontier = []
    for row in values:
        c, v = row["cost_mean_scaled"], row["variance_scaled"]
        if not any(
            other["cost_mean_scaled"] <= c
            and other["variance_scaled"] <= v
            and (other["cost_mean_scaled"] < c or other["variance_scaled"] < v)
            for other in values
        ):
            frontier.append(row["epsilon"])
    return frontier


def allocation_diagnostics(api):
    """C03/C04: actual saved current-gradient inputs; no training reruns."""
    directory = api.RUN / "allocation_diagnostics157"
    binary = api.RUN / "shadow157/allocation157"
    summary_path = directory / "ALLOCATION_DIAGNOSTICS157.json"
    shadow_path = api.RUN / "shadow157/SHADOW157.json"
    shadow = read(shadow_path)
    paths = {
        lane: api.RUN / "shadow157" / lane / "ALLOCATION_CALLS157.jsonl"
        for lane in api.lanes()
    }
    source = {
        "producer_sha256": sha(__file__),
        "binary": record(binary),
        "shadow_summary": record(shadow_path),
        "raw_inputs": {lane: record(p) for lane, p in paths.items()},
        "epsilon_grid": list(EPSILON_GRID),
        "primary_epsilon": 0.2,
        "feasible_minimum": 0.05,
    }
    if summary_path.exists():
        old = read(summary_path)
        if old["source"] != source:
            raise ValueError("allocation diagnostic sources changed; preserve old run")
        for lane, r in old["reports"].items():
            if sha(directory / lane / "GRID157.jsonl") != r["sha256"]:
                raise ValueError("allocation diagnostic raw result changed")
        return old
    before = stamp()
    reports = {}
    aggregate = []
    directory.mkdir(parents=True, exist_ok=True)
    for lane, path in paths.items():
        dest = directory / lane
        dest.mkdir(exist_ok=True)
        out_path = dest / "GRID157.jsonl"
        receipt_path = dest / "REPORT157.json"
        lane_source = {
            "input_sha256": sha(path),
            "binary_sha256": sha(binary),
            "producer_sha256": source["producer_sha256"],
            "epsilon_grid": list(EPSILON_GRID),
        }
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt["source"] != lane_source or receipt["output_sha256"] != sha(
                out_path
            ):
                raise ValueError("allocation lane result identity changed")
            rows = [json.loads(x) for x in out_path.read_text().splitlines()]
        else:
            if out_path.exists():
                raise ValueError(
                    "partial allocation output exists; retain and diagnose"
                )
            lane_before = stamp()
            rows = []
            calls = [json.loads(x) for x in path.read_text().splitlines()]
            if len(calls) != 48 or [x["step"] for x in calls] != list(range(1, 49)):
                raise ValueError("expected every actual 48-step sampler input")
            for call in calls:
                original = call["input"]
                tokens = original.split()
                if float(tokens[2]) != 0.2:
                    raise ValueError("primary floor differs from frozen .2")
                values = []
                for epsilon in EPSILON_GRID:
                    # The rows are untouched; only the declared diagnostic floor changes.
                    header, remaining = original.split("\n", 1)
                    n, d, _ = header.split()
                    raw = f"{n} {d} {epsilon:.17g}\n" + remaining
                    start = stamp()
                    proc = subprocess.run(
                        [str(binary)],
                        input=raw,
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    runtime = elapsed(start)
                    result = json.loads(proc.stdout)
                    if result["status"] != "ok" or result["p_is_exact_optimum"]:
                        raise ValueError("native allocation contract violated")
                    values.append(
                        {
                            "epsilon": epsilon,
                            "input_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                            "cost": runtime,
                            "output": result,
                            "cost_mean_scaled": result["cost_mean_scaled"],
                            "variance_scaled": result["variance_scaled"],
                            "j_scaled": result["j_scaled"],
                        }
                    )
                selected = min(values, key=lambda x: (x["j_scaled"], x["epsilon"]))
                primary = next(x for x in values if x["epsilon"] == 0.2)
                tolerance = 1e-12 * max(1.0, abs(primary["j_scaled"]))
                if selected["j_scaled"] > primary["j_scaled"] + tolerance:
                    raise AssertionError(
                        "grid containing .2 cannot be worse under its own objective"
                    )
                if abs(primary["j_scaled"] - call["output"]["j_scaled"]) > tolerance:
                    raise AssertionError(
                        "saved current-gradient objective failed native replay"
                    )
                rows.append(
                    {
                        "lane": lane,
                        "step": call["step"],
                        "source_input_sha256": hashlib.sha256(
                            original.encode()
                        ).hexdigest(),
                        "choices": values,
                        "selected_epsilon": selected["epsilon"],
                        "selected_j_scaled": selected["j_scaled"],
                        "primary_j_scaled": primary["j_scaled"],
                        "ratio_selected_over_primary": selected["j_scaled"]
                        / primary["j_scaled"]
                        if primary["j_scaled"] > 0
                        else None,
                        "pareto_epsilon": _pareto(values),
                        "selection_uses_current_training_gradient_only": True,
                        "head_retrained_for_each_epsilon": False,
                    }
                )
            out_path.write_text(
                "".join(
                    json.dumps(x, sort_keys=True, allow_nan=False) + "\n" for x in rows
                )
            )
            receipt = {
                "source": lane_source,
                "output_sha256": sha(out_path),
                "inputs": len(rows),
                "native_calls": len(rows) * len(EPSILON_GRID),
                "cost": elapsed(lane_before),
            }
            immutable(receipt_path, receipt)
        aggregate.extend(rows)
        reports[lane] = {
            **record(out_path),
            "cost": receipt["cost"],
            "inputs": receipt["inputs"],
            "native_calls": receipt["native_calls"],
        }
    if len(aggregate) != shadow["totals"]["native_sampler_calls"]:
        raise ValueError(
            "diagnostic input count differs from actual shadow native-call count"
        )
    finite_ratios = [
        x["ratio_selected_over_primary"]
        for x in aggregate
        if x["ratio_selected_over_primary"] is not None
    ]
    result = {
        "schema": "origin157_allocation_grid_pareto/v1",
        "source": source,
        "actual_current_gradient_inputs": len(aggregate),
        "native_grid_calls": len(aggregate) * len(EPSILON_GRID),
        "selected_epsilon_counts": dict(
            Counter(str(x["selected_epsilon"]) for x in aggregate)
        ),
        "pareto_width_counts": dict(
            Counter(str(len(x["pareto_epsilon"])) for x in aggregate)
        ),
        "max_selected_to_primary_j_ratio": max(finite_ratios, default=None),
        "reports": reports,
        "materialized_lane_cpu_ns": sum(x["cost"]["cpu_ns"] for x in reports.values()),
        "summary_creation_invocation_cost": elapsed(before),
        "primary_experiment_altered": False,
        "new_head_fits": 0,
        "performance_credit": False,
        "cost_scope": "c_i is already-paid teacher acquisition CPU proxy, not actual replay cost; diagnostic subprocess CPU is measured separately",
        "claim": "finite current-gradient grid dominance and cost-variance Pareto diagnostic; no heldout-learning or runtime-speedup claim",
    }
    immutable(summary_path, result)
    return result


def verify_analysis(api, analysis):
    """Independently verify the completed aggregate's exact declared inputs."""
    if (
        analysis.get("schema") != "origin157_analysis/v1"
        or analysis.get("status") != "completed"
        or set(analysis["namespaces"]) != set(NAMESPACES)
    ):
        raise ValueError("completed source-bound ANALYSIS157/v1 required")
    identity = analysis["identity"]
    expected_files = {
        "plan_sha256": api.D / "PLAN157.json",
        "analysis_source_sha256": api.D / "analyze157.py",
        "protocol_sha256": api.D / "ANALYSIS_PROTOCOL157.json",
        "binding_selection_sha256": api.RUN / "analysis157/BINDING_SELECTION157.json",
    }
    for key, path in expected_files.items():
        if identity[key] != sha(path):
            raise ValueError("analysis identity mismatch: " + key)
    # analyze157 canonicalizes with the JSON default ensure_ascii=True.
    manifest_sha = hashlib.sha256(
        json.dumps(
            analysis["inputs"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    if identity["input_manifest_sha256"] != manifest_sha:
        raise ValueError("analysis input manifest digest mismatch")
    total_bytes = 0
    for name, expected in analysis["inputs"].items():
        location, tail = name.split("/", 1)
        if (
            location not in ("ROOT", "RUN", "DATA")
            or Path(tail).is_absolute()
            or ".." in Path(tail).parts
        ):
            raise ValueError("analysis input path outside declared roots")
        path = Path(getattr(api, location)) / tail
        before = path.stat()
        actual = sha(path)
        after = path.stat()
        if actual != expected or (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("analysis source changed: " + name)
        total_bytes += after.st_size
    coverage = analysis["coverage"]
    for key, expected in {
        "fits": 414,
        "inference": 414,
        "binding_cells": 1472,
        "external_starts": 76,
        "shadow_lanes": 23,
    }.items():
        if coverage[key] != expected:
            raise ValueError("analysis campaign coverage incomplete: " + key)
    if coverage["native_games"] < 1104:
        raise ValueError("primary native game panel incomplete")
    for namespace in NAMESPACES:
        for event in analysis["namespaces"][namespace].values():
            value = {
                "identity": identity,
                "namespace": event["namespace"],
                "consumer": event["consumer"],
                "comparison": event["comparison"],
                "estimand": event["estimand"],
                "components": event["component_ids"],
            }
            expected = hashlib.sha256(
                json.dumps(
                    value, sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode()
            ).hexdigest()
            if event["evidence_id"] != expected:
                raise ValueError("analysis event source identity mismatch")
            if not set(event["component_ids"]).issubset(
                set(analysis["inputs"].values())
            ):
                raise ValueError("event references undeclared raw input")
    return {
        "verified_files": len(analysis["inputs"]),
        "verified_bytes": total_bytes,
        "input_manifest_sha256": manifest_sha,
        "analysis_identity": identity,
        "coverage": coverage,
    }


def stream_supplement(api, analysis):
    """Admit the actual transport rescue without rewriting the frozen analyzer."""
    summary_path = api.RUN / "stream157/STREAM157.json"
    summary = read(summary_path)
    if (
        summary.get("schema") != "origin157_stream_summary/v1"
        or summary.get("status") != "completed"
        or summary["lanes"] != 23
        or summary["native_frames"] != 1104
        or summary["native_process_starts"] != 23
        or summary["new_head_updates"] != 1104
        or not summary["all_heads_and_trajectories_exact"]
    ):
        raise ValueError("complete exact-parity persistent transport study required")
    if summary["source"]["plan_sha256"] != sha(api.PLAN):
        raise ValueError("stream supplement PLAN changed")
    checked = {}

    def check(path, expected=None):
        value = sha(path)
        if expected is not None and value != expected:
            raise ValueError("stream supplement source changed: " + str(path))
        checked[str(path)] = value
        return value

    check(summary_path)
    producer = summary["source"]["producer"]
    for name in (
        "stream157.py",
        "allocation_stream157.rs",
        "shadow157.py",
        "allocation157.rs",
    ):
        check(api.D / name, producer[name])
    check(api.RUN / "stream157/allocation_stream157", producer["binary_sha256"])
    old_summary_path = api.RUN / "shadow157/SHADOW157.json"
    check(old_summary_path, summary["source"]["original_shadow"]["sha256"])
    old_summary = read(old_summary_path)
    if set(summary["reports"]) != set(api.lanes()):
        raise ValueError("stream supplement lane coverage changed")
    families = {f: [] for f in FAMILIES}
    components = [sha(summary_path)]
    lane_details = {}
    for lane in api.lanes():
        path = api.RUN / "stream157" / lane / "REPORT157.json"
        check(path, summary["reports"][lane])
        row = read(path)
        if row["source"]["producer"] != producer or row["source"]["plan_sha256"] != sha(
            api.PLAN
        ):
            raise ValueError("stream lane producer/PLAN mismatch")
        if any(
            row[key] is not True
            for key in (
                "all_native_metrics_equal_excluding_elapsed",
                "all_current_gradient_input_bytes_equal",
                "trajectory_equal",
                "head_bytes_equal",
                "evaluation_equal",
            )
        ):
            raise ValueError("persistent transport changed algorithm outputs")
        for key, name in [
            ("original_report", "REPORT157.json"),
            ("original_heads", "HEADS157.npz"),
            ("original_calls", "ALLOCATION_CALLS157.jsonl"),
        ]:
            check(api.RUN / "shadow157" / lane / name, row["source"][key]["sha256"])
        original_path = api.RUN / "shadow157" / lane / "REPORT157.json"
        check(original_path, old_summary["reports"][lane])
        original = read(original_path)
        for name, expected in row["archives"].items():
            check(api.RUN / "stream157" / lane / name, expected)
        a = row["phase_cost"]["cpu_ns"]
        b = original["sampled"]["costvar"]["cost"]["cpu_ns"]
        if a <= 0 or b <= 0 or row["oneshot_reference_phase_cpu_ns"] != b:
            raise ValueError("stream/oneshot cost boundary or value invalid")
        gain = 1 - a / b
        if abs(gain - row["relative_cpu_saving"]) > 1e-12:
            raise ValueError("stream cost ratio inconsistency")
        family = api.family(lane)
        if family not in families:
            raise ValueError("stream lane family unknown")
        families[family].append(gain)
        lane_details[lane] = {"gain": gain, "stream_cpu_ns": a, "oneshot_cpu_ns": b}
        components.extend((sha(path), sha(original_path)))
    fs = {}
    for family, gains in families.items():
        if not gains:
            raise ValueError("stream family missing")
        value = math.fsum(gains) / len(gains)
        fs[family] = {
            "status": "observed",
            "gain": value,
            "lower": value,
            "upper": value,
            "lanes": len(gains),
            "expected_lanes": len(gains),
            "observations": len(gains),
            "unknown": 0,
            "alias_excluded": 0,
        }
    macro_gain = math.fsum(row["gain"] for row in fs.values()) / len(FAMILIES)
    supplement_source = {
        "kind": "supplemental_stream157_frozen_analyzer_unchanged",
        "summary": record(summary_path),
        "input_files": checked,
        "input_manifest_sha256": digest(checked),
        "lane_costs": lane_details,
    }
    event = {
        "name": "stream_vs_oneshot",
        "namespace": "cost",
        "consumer": "allocation_stream157",
        "comparison": "persistent_stream/oneshot",
        "estimand": "relative actual 48-step sampled-head phase CPU saving including native lifecycle, Gram, scoring, updates and query parity audits",
        "unit": "dimensionless_relative_cpu_saving",
        "lp_group": "stream_vs_oneshot_same_sampled_head48",
        "component_ids": sorted(set(components)),
        "families": fs,
        "macro": {
            "status": "complete",
            "gain": macro_gain,
            "lower": macro_gain,
            "upper": macro_gain,
        },
        "credit_eligible": True,
        "reason": "same current-gradient inputs, probabilities, metrics, trajectory and final head bytes; measured complete sampled phase",
        "evidence_id": digest(
            {
                "source": supplement_source,
                "consumer": "allocation_stream157",
                "comparison": "persistent_stream/oneshot",
                "components": sorted(set(components)),
            }
        ),
        "supplemental_source": supplement_source,
        "limitations": "historical isolated one-shot versus later stream run; no uniform-sampler advantage or new learning/strength evidence",
    }
    effective = deepcopy(analysis)
    if "stream_vs_oneshot" in effective["namespaces"]["cost"]:
        raise ValueError("stream event already defined in frozen primary analysis")
    effective["namespaces"]["cost"]["stream_vs_oneshot"] = event
    return effective, supplement_source


def run(api, stage="C10"):
    before = stamp()
    directory = api.RUN / "harness157"
    directory.mkdir(parents=True, exist_ok=True)
    analysis_path = api.RUN / "analysis157/ANALYSIS157.json"
    analysis = read(analysis_path)
    verified = verify_analysis(api, analysis)
    analysis, supplement = stream_supplement(api, analysis)
    plan_path = api.D / "PLAN157.json"
    source = {
        "producer": record(__file__),
        "analysis": record(analysis_path),
        "plan": record(plan_path),
        "verified_analysis": verified,
        "supplemental_stream": supplement,
    }
    harness_path = api.D / "MATHHARNESS157.json"
    harness = read(harness_path)
    if stage not in ("C08", "C09", "C10"):
        raise ValueError("explicit C08/C09/C10 materialization stage required")
    n_coding = int(stage[1:])
    expected_candidates = {f"N157-R{i:02d}" for i in range(1, 11)} | {
        f"N157-C{i:02d}" for i in range(1, n_coding + 1)
    }
    if set(harness["candidates"]) != expected_candidates:
        raise ValueError(
            f"{stage} requires exactly its {10 + n_coding} chronologically admitted candidates"
        )
    parent_before = digest(harness["parent"])
    evidence_before = deepcopy(harness.get("evidence", {}))
    original_path = directory / "MATHHARNESS157_BEFORE.json"
    if not original_path.exists():
        immutable(original_path, deepcopy(harness))
    stage_before_path = directory / stage / "MATHHARNESS157_BEFORE.json"
    if not stage_before_path.exists():
        immutable(stage_before_path, deepcopy(harness))
    repairs = correct_priors(harness)
    additions, duplicates = add_events(harness, analysis, source["analysis"], stage)
    harness["namespace_weights157"] = namespace_weights(harness)
    harness["proposal_semantics157"] = {
        "global_log_priority": "lineage-only exploratory prior, not an average of incompatible outcomes",
        "empirical_priorities": "separate namespace and measurement-unit distributions; equal family weighting",
        "events": "immutable semantic consumer/comparison/estimand/raw-component identity; reruns add zero credit",
        "cross_context_rule": "fixed equal-context mean within candidate/namespace/unit; correlated, not independent trials",
    }
    robust = robust_groups(analysis, harness["candidates"])
    diagnostics = allocation_diagnostics(api)
    mutations = historical_registry(api)
    mutations["materialization_stage"] = stage
    mutations["current157_candidates"] = deepcopy(harness["candidates"])
    mutations["executed_current_consumers"] = current_consumer_records(harness)
    pending_ids = sorted(
        set(harness["deferred_evidence157"]) - set(harness["evidence157"])
    )
    harness["pending_deferred_event_ids"] = pending_ids
    mutations["deferred_current_consumer_events"] = [
        {
            "event_id": key,
            "candidate": harness["deferred_evidence157"][key]["candidate"],
            "execution_evidence_present": True,
            "priority_admission_pending": True,
            "new_performance_credit": 0.0,
        }
        for key in pending_ids
    ]
    mutations["diagnostics"] = {
        "allocation": record(
            api.RUN / "allocation_diagnostics157/ALLOCATION_DIAGNOSTICS157.json"
        ),
        "historical_entries_individually_executed": 0,
    }
    if (
        digest(harness["parent"]) != parent_before
        or harness.get("evidence", {}) != evidence_before
    ):
        raise AssertionError("parent state or inherited evidence changed")
    harness["status"] = (
        "source_bound_namespace_updated_"
        + stage
        + ("_final_admission" if stage == "C10" else "_partial_admission")
    )
    harness["materialization_stage"] = stage
    harness["contracts"].update(
        {
            "lineage_transfer_coefficient": TRANSFER,
            "no_cross_unit_aggregation": True,
            "historical_registry_entries_are_not_executions": True,
        }
    )
    harness["robust_proposal157"] = {
        "path": str(directory / "ROBUST157.json"),
        "semantic_sha256": digest(robust),
    }
    for event_id, entry in harness["evidence157"].items():
        immutable(directory / "events" / (event_id.split(":")[1] + ".json"), entry)
    for event_id, entry in harness["deferred_evidence157"].items():
        immutable(directory / "deferred" / (event_id.split(":")[1] + ".json"), entry)
    # Immutable source+candidate snapshot identifies each materialization. Later
    # invocations cannot relabel a short resume interval as the original cost.
    update_key = digest(
        {
            "source": source,
            "stage": stage,
            "candidate_ids": sorted(harness["candidates"]),
            "prior_repairs": repairs,
            "event_ids": sorted(harness["evidence157"]),
        }
    )
    snapshot = directory / "updates" / update_key
    snapshot.mkdir(parents=True, exist_ok=True)
    immutable(snapshot / "MATHHARNESS157.json", harness)
    immutable(snapshot / "MUTATIONS157.json", mutations)
    immutable(snapshot / "ROBUST157.json", robust)
    # Public paths are the current materialization; original parent and snapshots
    # remain exact and therefore independently reviewable.
    write(harness_path, harness)
    write(api.D / "MUTATIONS157.json", mutations)
    write(directory / "ROBUST157.json", robust)
    receipt_path = snapshot / "HARNESS_UPDATE157.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
    else:
        receipt = {
            "schema": "origin157_harness_update/v1",
            "status": "completed",
            "stage": stage,
            "admission_status": "final" if stage == "C10" else "partial",
            "source": source,
            "update_key": update_key,
            "harness_before": record(original_path),
            "stage_harness_before": record(stage_before_path),
            "parent_semantic_sha256": parent_before,
            "parent_unchanged": True,
            "inherited_evidence_unchanged": True,
            "prior_repairs": repairs,
            "new_event_ids": additions,
            "duplicate_event_ids_at_creation": duplicates,
            "unique_events": len(harness["evidence157"]),
            "unique_semantic_component_atoms": len(harness["components157"]),
            "pending_deferred_event_ids": pending_ids,
            "deferred_events_admitted_this_stage": [
                key for key in additions if key in harness["deferred_evidence157"]
            ],
            "raw_unique_component_files": len(
                {
                    c
                    for x in harness["evidence157"].values()
                    for c in x["context"]["component_ids"]
                }
            ),
            "namespace_event_counts": dict(
                Counter(
                    x["context"]["namespace"] for x in harness["evidence157"].values()
                )
            ),
            "nonzero_priority_events": sum(
                x["priority_update"]["score"] != 0
                for x in harness["evidence157"].values()
            ),
            "strength_zero_credit_events": [
                key
                for key, x in sorted(harness["evidence157"].items())
                if x["context"]["namespace"] == "strength"
                and x["priority_update"]["score"] == 0
            ],
            "historical_payloads": mutations["retained_payload_objects"],
            "historical_contexts": mutations["contexts"],
            "historical_individual_mutations_executed": 0,
            "current_candidates": len(harness["candidates"]),
            "robust_groups": len(robust["groups"]),
            "leave_one_family_out_solves": len(robust["groups"]) * len(FAMILIES),
            "allocation_diagnostic_inputs": diagnostics[
                "actual_current_gradient_inputs"
            ],
            "artifacts": {
                name: record(snapshot / name)
                for name in (
                    "MATHHARNESS157.json",
                    "MUTATIONS157.json",
                    "ROBUST157.json",
                )
            },
            "first_materialization_cost": elapsed(before),
            "credit_scope": "direct consumer and declared namespace/unit; no ancestral propagation or probability-of-strength claim",
        }
        immutable(receipt_path, receipt)
    write(directory / "HARNESS_UPDATE157.json", receipt)
    immutable(directory / stage / "HARNESS_UPDATE157.json", receipt)
    immutable(api.D / ("HARNESS_UPDATE157_" + stage + ".json"), receipt)
    write(api.D / "HARNESS_UPDATE157.json", receipt)
    return receipt


def ordering_self_test():
    """A serialized dict reorders keys; all derived lists must be canonical."""
    keys = ("order_a", "order_b", "order_c")
    harness = {
        "parent": {"candidates": {"P": {"log_priority": 0.4}}},
        "candidates": {
            "N157-R01": {
                "lineage": ["P"],
                "initial_log_priority": 0.1,
                "log_priority": 0.1,
                "empirical_events": [],
                "empirical_consumers": ["cost/" + k for k in keys],
            }
        },
    }
    events = {}
    for i, key in enumerate(keys):
        gain = (0.1, 0.2, -0.1)[i]
        events[key] = {
            "namespace": "cost",
            "consumer": key,
            "comparison": key + "/baseline",
            "estimand": "synthetic CPU ratio",
            "evidence_id": "synthetic_" + key,
            "unit": "relative",
            "lp_group": key,
            "component_ids": [str(i + 1) * 64],
            "credit_eligible": True,
            "families": {
                f: {"status": "observed", "gain": gain, "lower": gain, "upper": gain}
                for f in FAMILIES
            },
            "macro": {"gain": gain, "lower": gain, "upper": gain},
        }
    add_events(
        harness,
        {"namespaces": {"cost": events, "learning": {}, "strength": {}}},
        {"source": "synthetic_ordering_fixture"},
        stage="C08",
    )
    harness["evidence157"] = dict(sorted(harness["evidence157"].items(), reverse=True))
    first_weights = namespace_weights(harness)
    first = {
        "candidates": deepcopy(harness["candidates"]),
        "weights": first_weights,
        "consumers": current_consumer_records(harness),
    }
    reloaded = json.loads(canonical(harness))
    second_weights = namespace_weights(reloaded)
    second = {
        "candidates": reloaded["candidates"],
        "weights": second_weights,
        "consumers": current_consumer_records(reloaded),
    }
    if canonical(first) != canonical(second):
        raise AssertionError("JSON dict roundtrip changed derived event-list order")
    before_count = len(reloaded["evidence157"]), len(reloaded["components157"])
    new, duplicate = add_events(
        reloaded,
        {"namespaces": {"cost": events, "learning": {}, "strength": {}}},
        {"source": "reanalysis_same_components"},
        stage="C08",
    )
    if (
        new
        or len(duplicate) != 3
        or before_count
        != (len(reloaded["evidence157"]), len(reloaded["components157"]))
    ):
        raise AssertionError("serialized replay credited repeated components")
    return {
        "status": "passed",
        "synthetic_events": 3,
        "candidate_namespace_and_consumer_lists_byte_equal_after_json_roundtrip": True,
        "replay_new_event_count": len(new),
        "replay_duplicate_count": len(duplicate),
        "event_and_atom_counts_unchanged": True,
        "campaign_data_used": False,
    }


def self_test():
    """Small semantic counterexamples; run outside controlled cost windows."""
    parent = {"P": {"log_priority": 0.4}}
    harness = {
        "parent": {"candidates": parent},
        "candidates": {
            "N157-R01": {"lineage": ["P"], "log_priority": 0.0, "empirical_events": []}
        },
    }
    repairs = correct_priors(harness)
    assert (
        harness["candidates"]["N157-R01"]["initial_log_priority"] == 0.1
        and len(repairs) == 1
    )

    def event(namespace, gain=0.1, lower=0.1, upper=0.1):
        return {
            "namespace": namespace,
            "consumer": "PC",
            "comparison": "PC/P",
            "estimand": "cpu",
            "evidence_id": "original_analysis",
            "unit": "relative",
            "lp_group": "same-workload",
            "component_ids": ["a" * 64],
            "credit_eligible": True,
            "families": {
                f: {"status": "observed", "gain": gain, "lower": lower, "upper": upper}
                for f in FAMILIES
            },
            "macro": {"gain": gain, "lower": lower, "upper": upper},
        }

    analysis = {
        "namespaces": {
            "cost": {"pc_vs_p_fit": event("cost")},
            "learning": {},
            "strength": {},
        }
    }
    a, d = add_events(harness, analysis, {"sha256": "first"})
    assert len(a) == 1 and not d
    analysis["namespaces"]["cost"]["pc_vs_p_fit"]["evidence_id"] = (
        "new_producer_same_raw"
    )
    a, d = add_events(harness, analysis, {"sha256": "second"})
    assert not a and len(d) == 1
    weights = namespace_weights(harness)
    assert (
        abs(
            weights["cost"]["relative"]["candidates"]["N157-R01"]["empirical_score"]
            - 0.1
        )
        < 1e-14
    )
    # A physically executed consumer may precede its chronological candidate
    # admission. It must claim neither a priority update nor component atoms.
    future = event("learning")
    future["consumer"] = "coreset4"
    future["comparison"] = "coreset/full"
    analysis["namespaces"]["learning"]["coreset_vs_full"] = future
    atoms_before = len(harness["components157"])
    add_events(harness, analysis, {"sha256": "same_data"}, stage="C08")
    assert (
        len(harness["deferred_evidence157"]) == 1
        and len(harness["components157"]) == atoms_before
    )
    assert len(harness["evidence157"]) == 1
    harness["candidates"]["N157-C10"] = {
        "lineage": ["P"],
        "initial_log_priority": 0.1,
        "log_priority": 0.1,
        "empirical_events": [],
    }
    a, d = add_events(harness, analysis, {"sha256": "same_data"}, stage="C10")
    assert (
        len(a) == 1
        and len(d) == 1
        and len(harness["components157"]) == atoms_before + 1
    )
    admitted = harness["evidence157"][a[0]]
    assert admitted["previously_deferred"] and admitted["stage_admitted"] == "C10"
    a, d = add_events(harness, analysis, {"sha256": "same_data"}, stage="C10")
    assert not a and len(d) == 2
    uncertain = panel_score("strength", event("strength", 0.05, -0.1, 0.2))
    assert (
        uncertain["score"] == 0
        and uncertain["reason"] == "completion_interval_contains_zero"
    )
    missing = event("cost")
    missing["families"]["chess"]["status"] = "missing"
    assert panel_score("cost", missing)["score"] == 0
    changed = event("cost")
    changed["macro"]["gain"] = 0.2
    try:
        panel_score("cost", changed)
    except ValueError:
        pass
    else:
        raise AssertionError("family macro mismatch was not rejected")
    lp = solve_robust(
        [[0.0, 2.0, 0.0], [0.0, 0.0, 2.0]], ["zero", "A", "B"], ["f1", "f2"]
    )
    assert abs(lp["worst_family_gain"] - 1.0) < 1e-8
    assert abs(lp["weights"]["A"] - 0.5) < 1e-8 and abs(lp["weights"]["B"] - 0.5) < 1e-8
    pareto = _pareto(
        [
            {"epsilon": 0.1, "cost_mean_scaled": 1.0, "variance_scaled": 2.0},
            {"epsilon": 0.2, "cost_mean_scaled": 2.0, "variance_scaled": 1.0},
            {"epsilon": 0.3, "cost_mean_scaled": 3.0, "variance_scaled": 3.0},
        ]
    )
    assert pareto == [0.1, 0.2]
    ordering_self_test()
    return {
        "schema": "origin157_harness_self_test/v1",
        "status": "passed",
        "checks": [
            "early_prior_repair",
            "same_raw_new_producer_no_recredit",
            "stage_deferred_atoms_unclaimed_then_admitted_once",
            "canonical_event_order_after_json_roundtrip",
            "context_mean_not_sum",
            "strength_zero_crossing",
            "missing_family",
            "macro_consistency",
            "nontrivial_robust_LP",
            "Pareto_dominance",
        ],
        "synthetic_controls_are_campaign_evidence": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test")
    update = commands.add_parser("update")
    update.add_argument("--stage", choices=("C08", "C09", "C10"), required=True)
    args = parser.parse_args()
    if args.command == "self-test":
        print(json.dumps(self_test(), sort_keys=True))
    else:
        import research157 as api

        print(json.dumps(run(api, args.stage), sort_keys=True))
