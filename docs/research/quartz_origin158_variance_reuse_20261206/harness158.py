"""Source-bound Origin158 evidence admission and compatible namespace priors.

The scalar weights are declared research scheduling heuristics. They are not
Bayesian posterior probabilities or independent-replication counts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

PARENT_HARNESS_SHA = "a6365d9cdef8c106ef3047af1c54a8729cfa94a2f46c90434f794ec8b0bd4fe2"
PARENT_MUTATIONS_SHA = (
    "aca7b01b3b10096ca961b9f8950606b55410a18c10dc06374e152ee283dc692f"
)
PRIOR_FACTOR = 0.25
SCORE_LIMIT = 0.25
EXPLORATION = 0.2
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
PRIMARY_CONTEXT = {
    ("cost", "dimensionless_relative_cpu_saving"): "head_fixed96",
    ("learning", "nats_per_root"): "head_fixed96",
    ("learning", "dimensionless_relative_test_loss_reduction"): "fullnetwork48_test",
    (
        "root_proxy",
        "dimensionless_named512_reference_proxy_regret",
    ): "named512_horizon3",
    ("strength", "signed_terminal_utility"): "native_transfer",
    ("strength", "expected_score_difference"): "external_diagnostic",
    ("stopping", "dimensionless_budget_overshoot_fraction"): "head_cpu_limited",
}
DIRECT_CONSUMERS = {
    "head158:cv_adaptive1": "N158-R03",
    "head158:cv_damped1": "N158-R05",
    "head158:predictable_stop": "N158-R07",
    "head158:cv_adaptive1_deployed_root": "N158-R03",
    "engine158:J_vs_F_learning": "N158-R06",
    "engine158:J_vs_F_root": "N158-R06",
    "engine158:J_vs_F_transfer": "N158-R06",
}
DERIVED_CANDIDATE_FIELDS = {"namespace_priorities", "empirical_events"}
NON_EMPIRICAL_STATUSES = {
    "derived",
    "numerically_checked",
    "implementation_verified",
    "reserve_prototype",
    "diagnostic",
    "blocked",
}


class ContractError(ValueError):
    """An input cannot support the requested scientific accounting."""


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    text = (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    )
    if path.exists() and path.read_text() == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return True


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label}: expected a finite number")
    if not math.isfinite(value):
        raise ContractError(f"{label}: nonfinite value")
    return float(value)


def file_record(path):
    path = Path(path)
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def verify_sources(records):
    """Read back exact declared source files; no experiment is rerun."""
    checked = {}
    for item in records:
        path = Path(item["path"])
        key = (str(path), item["sha256"])
        if key in checked:
            continue
        if not path.is_file() or sha(path) != item["sha256"]:
            raise ContractError(f"source identity mismatch: {path}")
        if "bytes" in item and path.stat().st_size != item["bytes"]:
            raise ContractError(f"source byte count mismatch: {path}")
        checked[key] = True
    return len(checked)


def scheduling_distribution(scores):
    if not scores:
        return {}
    values = {k: finite(v, "log priority") for k, v in scores.items()}
    top = max(values.values())
    exps = {k: math.exp(values[k] - top) for k in sorted(values)}
    total = math.fsum(exps.values())
    n = len(values)
    return {
        k: EXPLORATION / n + (1 - EXPLORATION) * exps[k] / total for k in sorted(values)
    }


def compatible_prior(candidate, parent, namespace, unit):
    consulted = []
    used = []
    for cid in sorted(set(candidate.get("lineage", []))):
        if cid not in parent["candidates"]:
            raise ContractError(f"direct parent is not a final157 candidate: {cid}")
        old = parent["candidates"][cid]
        slot = old.get("namespace_priorities", {}).get(namespace, {}).get(unit)
        consulted.append(cid)
        if slot is None:
            continue
        value = finite(slot["log_priority"], f"parent {cid}/{namespace}/{unit}")
        used.append(
            {
                "candidate_id": cid,
                "log_priority": value,
                "initial_log_priority": finite(
                    slot["initial_log_priority"], "old prior"
                ),
                "empirical_score": finite(
                    slot["empirical_score"], "old empirical score"
                ),
                "historical_event_ids": sorted(slot.get("event_ids", [])),
            }
        )
    total = (
        PRIOR_FACTOR * math.fsum(x["log_priority"] for x in used) / len(used)
        if used
        else 0.0
    )
    return {
        "log_prior": total,
        "rule": "0.25_mean_same_namespace_and_unit_final157_log_priority",
        "source_sha256": PARENT_HARNESS_SHA,
        "factor": PRIOR_FACTOR,
        "consulted_parents": consulted,
        "compatible_parents": used,
        "fallback": None
        if used
        else "no_compatible_parent_namespace_zero_empirical_fallback",
        "new_empirical_credit": 0,
        "historical_lineage_component": (
            PRIOR_FACTOR
            * math.fsum(x["initial_log_priority"] for x in used)
            / len(used)
            if used
            else 0.0
        ),
        "historical_empirical_component": (
            PRIOR_FACTOR * math.fsum(x["empirical_score"] for x in used) / len(used)
            if used
            else 0.0
        ),
        "interpretation": "declared scheduling prior, not new outcomes or a Bayesian posterior",
    }


def raw_atoms(event):
    result = {}
    for atom in event["raw_components"]:
        value = atom.get("sha256", "")
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ContractError("raw component requires a lower-case SHA-256")
        for field in ("role", "path", "component_id"):
            if not isinstance(atom.get(field), str) or not atom[field]:
                raise ContractError(f"raw component requires {field}")
        atom_id = "raw158:" + value
        # Content aliases remain one physical component, with all roles retained.
        entry = result.setdefault(atom_id, {"sha256": value, "uses": []})
        use = {k: atom[k] for k in ("role", "path", "component_id")}
        if use not in entry["uses"]:
            entry["uses"].append(use)
    for entry in result.values():
        entry["uses"].sort(key=canonical)
    return dict(sorted(result.items()))


def component_bindings(event):
    """Logical source roles are semantic; additional paths are provenance aliases."""
    bindings = {}
    for atom in event["raw_components"]:
        key = atom["component_id"]
        binding = {"role": atom["role"], "sha256": atom["sha256"]}
        if key in bindings and bindings[key] != binding:
            raise ContractError(
                "one raw component ID has conflicting semantic bindings"
            )
        bindings[key] = binding
    return dict(sorted(bindings.items()))


def validate_event(source):
    event = copy.deepcopy(source)
    required = {
        "key",
        "namespace",
        "unit",
        "context",
        "semantic_consumer",
        "candidate_id",
        "comparison",
        "estimand",
        "resource_contract",
        "workload_contract",
        "panel",
        "raw_components",
        "diagnostic",
        "evidence_status",
        "correlation_group",
    }
    missing = required - set(event)
    if missing:
        raise ContractError(f"event missing fields: {sorted(missing)}")
    if event.get("origin", 158) != 158:
        raise ContractError("historical events cannot be admitted as new158")
    event["origin"] = 158
    for field in (
        "key",
        "namespace",
        "unit",
        "context",
        "semantic_consumer",
        "comparison",
        "estimand",
        "correlation_group",
    ):
        if not isinstance(event[field], str) or not event[field]:
            raise ContractError(f"invalid event {field}")
    if (event["namespace"], event["unit"]) not in PRIMARY_CONTEXT:
        raise ContractError("unregistered namespace/unit pair")
    if not isinstance(event["diagnostic"], bool):
        raise ContractError("diagnostic must be a boolean")
    if event["evidence_status"] not in NON_EMPIRICAL_STATUSES | {
        "finite_empirical_panel"
    }:
        raise ContractError("unknown scientific evidence status")
    if event["evidence_status"] in NON_EMPIRICAL_STATUSES and not event["diagnostic"]:
        raise ContractError("nonempirical evidence must be explicitly diagnostic")
    cid = event["candidate_id"]
    expected = DIRECT_CONSUMERS.get(event["semantic_consumer"])
    if cid is not None and cid != expected:
        raise ContractError("candidate is not the declared direct scientific consumer")
    if cid is None and not event["diagnostic"]:
        raise ContractError("a performance event requires a registered direct consumer")
    if (
        event["semantic_consumer"] == "head158:predictable_stop"
        and not event["diagnostic"]
    ):
        raise ContractError(
            "predictable-stop invariants are diagnostics, not performance credit"
        )
    if not isinstance(event["raw_components"], list) or not event["raw_components"]:
        raise ContractError("event has no supporting raw components")
    atoms = raw_atoms(event)
    semantic_bindings = component_bindings(event)
    for field in ("resource_contract", "workload_contract"):
        if not isinstance(event[field], dict) or not event[field]:
            raise ContractError(f"event requires a nonempty {field}")
    panel = event["panel"]
    if panel is None:
        if not event["diagnostic"]:
            raise ContractError("performance event requires a panel")
    else:
        if not isinstance(panel, dict):
            raise ContractError("panel must be an object")
        for field in ("gain", "lower", "upper"):
            panel[field] = finite(panel[field], f"panel.{field}")
        if not panel["lower"] <= panel["gain"] <= panel["upper"]:
            raise ContractError("panel interval does not contain its point estimate")
        if panel.get("independent_trials") is True:
            raise ContractError(
                "finite shared-baseline panel is not an independence claim"
            )
    # Recipient and summary bytes are not scientific event identity.
    logical = {
        k: event[k]
        for k in (
            "origin",
            "namespace",
            "unit",
            "context",
            "semantic_consumer",
            "comparison",
            "estimand",
            "resource_contract",
            "workload_contract",
        )
    }
    correction = event.get("correction_of")
    if correction and not event.get("revision_reason"):
        raise ContractError("a correction requires a revision reason")
    identity = {
        "logical": logical,
        "raw_content_sha256": sorted(atoms),
        "correction_of": correction,
    }
    event_id = "empirical158:" + digest(identity)
    fingerprint = digest(
        {
            k: event.get(k)
            for k in (
                "candidate_id",
                "panel",
                "diagnostic",
                "evidence_status",
                "correlation_group",
                "eligibility",
                "revision_reason",
            )
        }
    )
    event["event_id"] = event_id
    event["logical_key_sha256"] = digest(logical)
    event["observation_fingerprint"] = fingerprint
    event["raw_semantic_bindings_sha256"] = digest(semantic_bindings)
    event["atom_ids"] = sorted(atoms)
    event["raw_components"] = sorted(event["raw_components"], key=canonical)
    event["source_summaries"] = sorted(event.get("source_summaries", []), key=canonical)
    event["independent_replication_claim"] = False
    return event, atoms


def event_score(event):
    if event["candidate_id"] is None:
        return 0.0, "no_registered_direct_consumer"
    if event["diagnostic"] or event["evidence_status"] in NON_EMPIRICAL_STATUSES:
        return 0.0, "diagnostic_or_nonempirical_no_performance_credit"
    panel = event["panel"]
    eligibility = event.get("eligibility", {})
    if not eligibility.get("all_required_families", True):
        return 0.0, "incomplete_declared_family_coverage"
    if eligibility.get("nonnull_outcomes", 1) <= 0:
        return 0.0, "byte_alias_or_no_nonnull_outcomes"
    if eligibility.get("undefined_cycle_voids", 0) > 0:
        return 0.0, "typed_cycle_void_has_no_defined_terminal_utility"
    gain = panel["gain"]
    if event["namespace"] == "strength":
        if panel.get("bounds_kind") != "finite_completion_range":
            raise ContractError(
                "native strength requires the declared completion bound"
            )
        if panel["lower"] <= 0 <= panel["upper"]:
            return 0.0, "completion_interval_contains_zero"
        gain = panel["lower"] if panel["lower"] > 0 else panel["upper"]
        reason = "bounded_completion_direction_finite_panel"
    else:
        reason = "finite_panel_exploration_heuristic"
    return max(-SCORE_LIMIT, min(SCORE_LIMIT, gain)), reason


def admit_events(previous, sources, registered_candidates, stage):
    ledger = copy.deepcopy(previous)
    active_by_key = {
        e["logical_key_sha256"]: eid
        for eid, e in ledger.items()
        if not e.get("superseded_by")
    }
    atoms = {}
    observed_new = []
    for source in sorted(sources, key=lambda x: (x["key"], x.get("correction_of", ""))):
        event, event_atoms = validate_event(source)
        eid = event["event_id"]
        for aid, item in event_atoms.items():
            target = atoms.setdefault(aid, {"sha256": item["sha256"], "uses": []})
            for use in item["uses"]:
                if use not in target["uses"]:
                    target["uses"].append(use)
        if eid in ledger:
            old = ledger[eid]
            if old["observation_fingerprint"] != event["observation_fingerprint"]:
                raise ContractError(
                    "same scientific event changed without an explicit correction"
                )
            if component_bindings(old) != component_bindings(event):
                raise ContractError(
                    "raw semantic binding changed without an explicit correction"
                )
            # A new source summary can be recorded without creating new credit.
            summaries = {
                canonical(x): x
                for x in old.get("source_summaries", [])
                + event.get("source_summaries", [])
            }
            old["source_summaries"] = [summaries[k] for k in sorted(summaries)]
            aliases = {
                canonical(x): x for x in old["raw_components"] + event["raw_components"]
            }
            old["raw_components"] = [aliases[k] for k in sorted(aliases)]
            continue
        previous_id = active_by_key.get(event["logical_key_sha256"])
        correction = event.get("correction_of")
        if previous_id is not None:
            if correction != previous_id:
                raise ContractError(
                    "logical event reused with changed raw sources; correction required"
                )
            ledger[previous_id]["superseded_by"] = eid
        elif correction:
            raise ContractError(
                "correction does not identify the active original logical event"
            )
        event["first_observed_stage"] = stage
        event["admission_stage"] = None
        event["was_deferred"] = False
        event["superseded_by"] = None
        ledger[eid] = event
        active_by_key[event["logical_key_sha256"]] = eid
        observed_new.append(eid)

    newly_admitted = []
    for eid in sorted(ledger):
        event = ledger[eid]
        if event.get("superseded_by"):
            event["active_state"] = "superseded"
            continue
        cid = event["candidate_id"]
        if cid is not None and cid not in registered_candidates:
            event["was_deferred"] = True
            event["active_state"] = "deferred"
            event["score"] = 0.0
            event["score_reason"] = "future_candidate_not_admitted"
            continue
        if event["admission_stage"] is None:
            event["admission_stage"] = stage
            newly_admitted.append(eid)
        event["active_state"] = (
            "diagnostic" if event["diagnostic"] or cid is None else "admitted"
        )
        event["score"], event["score_reason"] = event_score(event)

    # Rebuild use records from the complete historical158 ledger, including corrections.
    atoms = {}
    for eid, event in sorted(ledger.items()):
        for aid, item in raw_atoms(event).items():
            entry = atoms.setdefault(
                aid,
                {
                    "sha256": item["sha256"],
                    "uses": [],
                    "event_ids": [],
                    "admitted_support_event_ids": [],
                },
            )
            entry["event_ids"].append(eid)
            for use in item["uses"]:
                if use not in entry["uses"]:
                    entry["uses"].append(use)
            if event["active_state"] == "admitted":
                entry["admitted_support_event_ids"].append(eid)
    for item in atoms.values():
        item["uses"].sort(key=canonical)
        item["event_ids"] = sorted(set(item["event_ids"]))
        item["admitted_support_event_ids"] = sorted(
            set(item["admitted_support_event_ids"])
        )
        item["shared_component"] = len(item["event_ids"]) > 1
        item["independent_replication_count"] = None
    return (
        dict(sorted(ledger.items())),
        dict(sorted(atoms.items())),
        {
            "new_observed_event_ids": observed_new,
            "newly_admitted_event_ids": newly_admitted,
        },
    )


def typed_priorities(candidates, parent, ledger):
    pairs = set(PRIMARY_CONTEXT)
    for old in parent["candidates"].values():
        pairs.update(
            (namespace, unit)
            for namespace, values in old.get("namespace_priorities", {}).items()
            for unit in values
        )
    pairs.intersection_update(PRIMARY_CONTEXT)
    events = [e for e in ledger.values() if e["active_state"] == "admitted"]
    contracts = {}
    for event in events:
        context_key = (event["namespace"], event["unit"], event["context"])
        identity = digest(
            {
                field: event[field]
                for field in ("resource_contract", "workload_contract")
            }
        )
        if context_key in contracts and contracts[context_key] != identity:
            raise ContractError(
                "context label reused for incompatible resource or workload contracts"
            )
        contracts[context_key] = identity
    distributions = {}
    transitions = {}
    for namespace, unit in sorted(pairs):
        primary = PRIMARY_CONTEXT[(namespace, unit)]
        contexts = {primary}
        contexts.update(
            e["context"]
            for e in events
            if e["namespace"] == namespace and e["unit"] == unit
        )
        inherited = {
            cid: compatible_prior(c, parent, namespace, unit)
            for cid, c in sorted(candidates.items())
        }
        prior_scores = {cid: p["log_prior"] for cid, p in inherited.items()}
        prior_weights = scheduling_distribution(prior_scores)
        by_context = {}
        for context in sorted(contexts):
            records = {}
            for cid in sorted(candidates):
                selected = sorted(
                    (
                        e
                        for e in events
                        if e["candidate_id"] == cid
                        and e["namespace"] == namespace
                        and e["unit"] == unit
                        and e["context"] == context
                    ),
                    key=lambda e: e["event_id"],
                )
                # Distinct, correlated contrasts remain a declared fixed-context mean.
                score = (
                    math.fsum(e["score"] for e in selected) / len(selected)
                    if selected
                    else 0.0
                )
                records[cid] = {
                    "initial_log_priority": prior_scores[cid],
                    "empirical_score": score,
                    "log_priority": prior_scores[cid] + score,
                    "event_ids": [e["event_id"] for e in selected],
                    "aggregation": "fixed_equal_compatible_context_mean_not_likelihood",
                    "context": context,
                }
            current = scheduling_distribution(
                {cid: z["log_priority"] for cid, z in records.items()}
            )
            for cid in records:
                records[cid]["proposal_weight"] = current[cid]
            kl = (
                math.fsum(
                    current[cid] * math.log(current[cid] / prior_weights[cid])
                    for cid in current
                )
                if current
                else 0.0
            )
            increment = max(
                (abs(z["empirical_score"]) for z in records.values()), default=0.0
            )
            bound = (1 - EXPLORATION) * increment * increment / 2
            if kl > bound + 2e-13:
                raise ContractError(
                    "numerical namespace KL exceeds fixed-roster derived bound"
                )
            key = f"{namespace}/{unit}/{context}"
            transitions[key] = {
                "reference": "same_current_roster_compatible_parent_prior",
                "candidate_count": len(candidates),
                "rho": EXPLORATION,
                "actual_max_absolute_increment": increment,
                "kl_current_to_prior": kl,
                "derived_bound_nats": bound,
                "numerical_allowance": 2e-13,
                "candidate_admission_separately_accounted": True,
                "contract_sha256": contracts.get((namespace, unit, context)),
                "performance_guarantee": False,
            }
            by_context[context] = {
                "candidates": records,
                "prior_weights": prior_weights,
                "contract_sha256": contracts.get((namespace, unit, context)),
            }
        distributions.setdefault(namespace, {})[unit] = {
            "primary_context": primary,
            "contexts": by_context,
            "secondary_contexts_are_not_pooled": True,
        }
        for cid, candidate in candidates.items():
            slot = copy.deepcopy(by_context[primary]["candidates"][cid])
            slot.update(
                {
                    "primary_context": primary,
                    "inherited_prior": inherited[cid],
                    "contexts": {
                        ctx: copy.deepcopy(z["candidates"][cid])
                        for ctx, z in sorted(by_context.items())
                    },
                }
            )
            candidate.setdefault("namespace_priorities", {}).setdefault(namespace, {})[
                unit
            ] = slot
    for cid, candidate in candidates.items():
        candidate["empirical_events"] = sorted(
            e["event_id"] for e in events if e["candidate_id"] == cid
        )
    return distributions, transitions


MUTATION_ROUTES = {
    "typed_guard": (
        "retain exact typed identity and historical failure guard",
        "bind feature/mask/target/model/rule identities before current-gradient reuse",
    ),
    "teacher_transfer": (
        "retain the useful teacher or gradient-discrepancy component",
        "map to calibration-only shared-seed mixture or exact fixed-head target moment",
    ),
    "lifetime_gate": (
        "retain the paid lifetime and invalidation mechanism",
        "map to measured snapshot age/displacement refresh with all construction costs",
    ),
    "proof_to_shadow": (
        "retain the explicit finite equation and its assumptions",
        "map to a named finite158 reserve witness before any native claim",
    ),
    "coreset": (
        "retain represented-support and omission-correction information",
        "map to exact duplicate-row coalescing or inclusion-corrected residual sampling",
    ),
    "pc_cache": (
        "retain the cache identity and stored-control representation",
        "map to compatible stored-control population mean and current innovation",
    ),
    "variance_allocation": (
        "retain conditional variance and actual inclusion probabilities",
        "map to floor-constrained envelope allocation with exact finite-grid probabilities",
    ),
}


def classify_current157(candidate):
    text = " ".join(
        str(candidate.get(k, "")) for k in ("name", "definition", "consumer")
    ).lower()
    for words, kind in [
        (("coreset",), "coreset"),
        (("teacher",), "teacher_transfer"),
        (("binding", "lifetime"), "lifetime_gate"),
        (("cache", "stream", "transport"), "pc_cache"),
        (("variance", "gradient", "allocation", "gram"), "variance_allocation"),
        (("identity", "typed", "rule"), "typed_guard"),
    ]:
        if any(word in text for word in words):
            return kind
    return "proof_to_shadow"


def historical_registry(parent_mutations, parent, current_candidates, ledger):
    entries = []
    old_ids = set()
    for old in parent_mutations["entries"]:
        old_id = old["context_id"]
        if old_id in old_ids:
            raise ContractError("duplicate parent context ID")
        old_ids.add(old_id)
        kind = old.get("mutation", {}).get("kind", "proof_to_shadow")
        if kind not in MUTATION_ROUTES:
            raise ContractError(f"unknown retained historical mutation class: {kind}")
        useful, route = MUTATION_ROUTES[kind]
        entries.append(
            {
                "context_id": "origin158:inherited157:" + old_id,
                "candidate_id": old.get("candidate_id"),
                "inherited_context": copy.deepcopy(old),
                "inherited_failure_status_pointer": "/inherited_context",
                "source": {
                    "sha256": PARENT_MUTATIONS_SHA,
                    "json_pointer": f"/entries/context_id={old_id}",
                },
                "useful_component": {
                    "retained_class": kind,
                    "description": useful,
                    "original_component": copy.deepcopy(old.get("mutation", {})),
                },
                "proposed158_mutation": {
                    "kind": kind,
                    "operation": route,
                    "classification_basis": "retained157_named_operator",
                    "required_check": "typed assumptions, source identities, paid cost and named current consumer",
                },
                "historical_failure_status_upgraded": False,
                "individual_mutation_executed": False,
                "whole_candidate_rerun": False,
                "new_performance_credit": 0,
            }
        )
    for cid, old in sorted(parent["candidates"].items()):
        kind = classify_current157(old)
        useful, route = MUTATION_ROUTES[kind]
        entries.append(
            {
                "context_id": "origin158:final157:" + cid,
                "candidate_id": cid,
                "inherited_context": copy.deepcopy(old),
                "inherited_failure_status_pointer": "/inherited_context",
                "source": {
                    "sha256": PARENT_HARNESS_SHA,
                    "json_pointer": "/candidates/" + cid,
                },
                "useful_component": {
                    "retained_class": kind,
                    "description": useful,
                    "original_component": old.get("name", ""),
                },
                "proposed158_mutation": {
                    "kind": kind,
                    "operation": route,
                    "classification_basis": "explicit_documented_name_keyword_mapping_else_proof_reserve",
                    "required_check": "same as source plus current typed consumer witness",
                },
                "historical_failure_status_upgraded": False,
                "individual_mutation_executed": False,
                "whole_candidate_rerun": False,
                "new_performance_credit": 0,
            }
        )
    entries.sort(key=lambda z: z["context_id"])
    if len({x["context_id"] for x in entries}) != len(entries):
        raise ContractError("historical158 context collision")
    consumers = [
        {
            "event_id": eid,
            "candidate_id": e["candidate_id"],
            "semantic_consumer": e["semantic_consumer"],
            "source_atom_ids": e["atom_ids"],
            "status": e["active_state"],
            "score_reason": e["score_reason"],
            "score": e["score"],
            "whole_ancestral_candidate_rerun": False,
        }
        for eid, e in sorted(ledger.items())
        if not e.get("superseded_by")
    ]
    return {
        "schema": "origin158_historical_component_mutations/v1",
        "context_accounting": {
            "inherited157": len(parent_mutations["entries"]),
            "final157_candidates_added": len(parent["candidates"]),
            "retained158_contexts": len(entries),
        },
        "entries": entries,
        "operator_counts": dict(
            sorted(Counter(e["proposed158_mutation"]["kind"] for e in entries).items())
        ),
        "current158_candidates": copy.deepcopy(current_candidates),
        "current_scientific_consumer_receipts": consumers,
        "retained_source_payloads157": copy.deepcopy(
            parent_mutations.get("source_payloads", {})
        ),
        "source_payloads_meaning": "historical scalar priors, not791 full-text documents",
        "retained_original_source_provenance": copy.deepcopy(
            parent_mutations.get("sources", {})
        ),
        "all_historical_algorithms_rerun": False,
        "all_historical_contexts_individually_semantically_reviewed": False,
        "historical_individual_mutations_executed": 0,
        "historical_failure_status_upgrades": 0,
        "historical_new_empirical_credit": 0,
        "scope": "all retained contexts receive explicit component-preserving proposed routes; actual current consumer receipts are separate",
    }


def materialize(
    registry, parent, parent_mutations, analysis, stage, strict_prefix=True
):
    if stage not in ORDER:
        raise ContractError("unknown stage")
    candidates = copy.deepcopy(registry["candidates"])
    if strict_prefix:
        expected = {"N158-" + s for s in ORDER[: ORDER.index(stage) + 1]}
        if set(candidates) != expected:
            raise ContractError("candidate registry is not the admitted stage prefix")
    if analysis.get("schema") != "origin158_canonical_analysis/v1":
        raise ContractError("canonical analysis schema mismatch")
    ledger, atoms, delta = admit_events(
        registry.get("evidence158", {}), analysis["events"], set(candidates), stage
    )
    weights, transitions = typed_priorities(candidates, parent, ledger)
    result = copy.deepcopy(registry)
    result.update(
        {
            "schema": "origin158_identity_qualified_mathharness/v1",
            "materialization_stage": stage,
            "candidates": dict(sorted(candidates.items())),
            "evidence158": ledger,
            "components158": atoms,
            "namespace_weights158": weights,
            "scheduling_drift158": transitions,
            "pending_deferred_event_ids": sorted(
                eid for eid, e in ledger.items() if e["active_state"] == "deferred"
            ),
            "inherited_evidence157": {
                "source_sha256": PARENT_HARNESS_SHA,
                "retained_event_ids": sorted(parent.get("evidence157", {})),
                "new158_event_credit": 0,
                "reuse": "compatible namespace priors only",
            },
            "proposal_semantics158": {
                "prior_factor": PRIOR_FACTOR,
                "score_clip": [-SCORE_LIMIT, SCORE_LIMIT],
                "uniform_exploration_share": EXPLORATION,
                "primary_contexts": {
                    "/".join(k): v for k, v in sorted(PRIMARY_CONTEXT.items())
                },
                "not_bayesian_posteriors": True,
                "secondary_resource_contexts_not_pooled": True,
                "source_aliases_not_independent_replications": True,
                "global_lineage_fields_preserved": True,
            },
            "namespace_state": "materialized current evidence with compatible final157 priors",
        }
    )
    mutation = historical_registry(
        parent_mutations, parent, result["candidates"], ledger
    )
    previous_support = {
        aid
        for aid, item in registry.get("components158", {}).items()
        if item.get("admitted_support_event_ids")
    }
    current_support = {
        aid for aid, item in atoms.items() if item["admitted_support_event_ids"]
    }
    summary = {
        "schema": "origin158_harness_summary/v1",
        "stage": stage,
        "current_candidates": len(candidates),
        "historical_contexts": mutation["context_accounting"],
        "active_admitted_events": sum(
            e["active_state"] == "admitted" for e in ledger.values()
        ),
        "diagnostic_events": sum(
            e["active_state"] == "diagnostic" for e in ledger.values()
        ),
        "deferred_events": len(result["pending_deferred_event_ids"]),
        "superseded_events": sum(
            e["active_state"] == "superseded" for e in ledger.values()
        ),
        "raw_content_components": len(atoms),
        "admitted_support_components": len(current_support),
        "newly_admitted_support_components": len(current_support - previous_support),
        "admitted_support_definition": "source bytes supporting admitted events, including zero and negative scores; neither positive gains nor independent replications",
        "admitted_events_by_score_sign": {
            name: sum(
                e["active_state"] == "admitted" and predicate(e["score"])
                for e in ledger.values()
            )
            for name, predicate in (
                ("positive", lambda x: x > 0),
                ("zero", lambda x: x == 0),
                ("negative", lambda x: x < 0),
            )
        },
        "independent_replication_count": None,
        "inherited157_new_event_credit": 0,
        "original_P2_promoted": False,
        **delta,
    }
    return result, mutation, summary


def authoritative_candidates(registry):
    return {
        cid: {k: v for k, v in c.items() if k not in DERIVED_CANDIDATE_FIELDS}
        for cid, c in sorted(registry["candidates"].items())
    }


def clock_stamp():
    own = resource.getrusage(resource.RUSAGE_SELF)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        time.perf_counter_ns(),
        own.ru_utime + own.ru_stime,
        child.ru_utime + child.ru_stime,
    )


def elapsed(start):
    stop = clock_stamp()
    self_ns = round((stop[1] - start[1]) * 1e9)
    child_ns = round((stop[2] - start[2]) * 1e9)
    return {
        "wall_ns": stop[0] - start[0],
        "self_cpu_ns": self_ns,
        "waited_child_cpu_ns": child_ns,
        "total_cpu_ns": self_ns + child_ns,
        "scope": "source reads, analysis adapter, materialization and all output writes; final small receipt write excluded",
        "nested_timers_are_not_added": True,
    }


def run(api, stage="C08", analysis=None):
    """Materialize once; exact replay preserves artifact bytes and creation cost."""
    started = clock_stamp()
    d, run_dir, p157 = Path(api.D), Path(api.RUN), Path(api.P157)
    registry_path = d / "MATHHARNESS158.json"
    registry = read(registry_path)
    parent_path, mutation_path = (
        p157 / "MATHHARNESS157.json",
        p157 / "MUTATIONS157.json",
    )
    if (
        sha(parent_path) != PARENT_HARNESS_SHA
        or sha(mutation_path) != PARENT_MUTATIONS_SHA
    ):
        raise ContractError("final157 authority identity mismatch")
    parent, parent_mutations = read(parent_path), read(mutation_path)
    if analysis is None:
        from analysis_adapter158 import build_analysis

        analysis = build_analysis(api)
    all_sources = list(analysis.get("source_records", []))
    for event in analysis["events"]:
        all_sources.extend(event["raw_components"])
        all_sources.extend(event.get("source_summaries", []))
    verify_sources(all_sources)
    signature = digest(
        {
            "stage": stage,
            "candidates": authoritative_candidates(registry),
            "analysis": analysis,
            "parent_sha256": PARENT_HARNESS_SHA,
            "parent_mutations_sha256": PARENT_MUTATIONS_SHA,
            "materializer_sha256": sha(Path(__file__)),
        }
    )
    folder = run_dir / "harness158" / stage / signature[:20]
    receipt_path = folder / "MATERIALIZATION158.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt["input_signature"] != signature:
            raise ContractError("materialization receipt signature collision")
        verify_sources(receipt["outputs"])
        verify_sources(
            [
                {**record, "path": str(d / Path(record["path"]).name)}
                for record in receipt["outputs"]
            ]
        )
        return {
            "status": "exact_replay",
            "receipt": file_record(receipt_path),
            "new_event_count": 0,
            "new_empirical_credit": 0,
            "first_materialization_cost": receipt["creation_cost"],
            "creation_receipt_preserved": True,
        }
    result, mutation, summary = materialize(
        registry, parent, parent_mutations, analysis, stage, strict_prefix=True
    )
    if mutation["context_accounting"] != {
        "inherited157": 1091,
        "final157_candidates_added": 20,
        "retained158_contexts": 1111,
    }:
        raise ContractError("final historical registry count changed")
    result["materialization158"] = {
        "input_signature": signature,
        "stage": stage,
        "creation_receipt_path": str(receipt_path),
        "materializer_sha256": sha(Path(__file__)),
    }
    outputs = []
    documents = {
        "ANALYSIS158.json": analysis,
        "MATHHARNESS158.json": result,
        "MUTATIONS158.json": mutation,
        "HARNESS_SUMMARY158.json": summary,
        "WEIGHT_TRANSITIONS158.json": result["scheduling_drift158"],
    }
    for name, value in documents.items():
        write(folder / name, value)
        write(d / name, value)
        outputs.append(file_record(folder / name))
    receipt = {
        "schema": "origin158_harness_materialization_receipt/v1",
        "input_signature": signature,
        "stage": stage,
        "outputs": outputs,
        "creation_cost": elapsed(started),
        "source_identities": {
            "parent_harness": PARENT_HARNESS_SHA,
            "parent_mutations": PARENT_MUTATIONS_SHA,
            "materializer": sha(Path(__file__)),
        },
        "first_materialization_cost_preserved_on_replay": True,
        "summary": summary,
    }
    write(receipt_path, receipt)
    return {"status": "materialized", "receipt": file_record(receipt_path), **summary}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=ORDER, nargs="?", default="C08")
    args = parser.parse_args()
    import common158

    print(json.dumps(run(common158, args.stage), sort_keys=True))
