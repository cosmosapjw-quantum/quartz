"""Prospective context-locked research allocation with explicit inherited priors."""

import math
from common155 import *

PATH = D / "MATHHARNESS155.json"


def normalize(h):
    bank = h["candidates"]
    if not bank:
        return
    maximum = max(c["log_priority"] for c in bank.values())
    z = sum(math.exp(c["log_priority"] - maximum) for c in bank.values())
    for c in bank.values():
        c["proposal_weight"] = 0.8 * math.exp(
            c["log_priority"] - maximum
        ) / z + 0.2 / len(bank)
    assert abs(sum(c["proposal_weight"] for c in bank.values()) - 1.0) < 1e-12


def initialize():
    old = read(PD / "MATHHARNESS154.json")
    h = {
        "schema": "mathharness155/v4",
        "parent": {
            "head": BASE,
            "path": str(PD / "MATHHARNESS154.json"),
            "sha256": sha(PD / "MATHHARNESS154.json"),
            "candidates": old["candidates"],
            "empirical_components": len(old["components"]),
            "evidence_sha256": hashlib.sha256(
                json.dumps(old["evidence"], sort_keys=True).encode()
            ).hexdigest(),
        },
        "candidates": {},
        "stage_history": [],
        "evidence": {},
        "components": {},
        "contracts": {
            "proposal_floor": 0.2,
            "lineage_transfer_coefficient": 0.25,
            "lineage_prior_is_exploratory_not_empirical": True,
            "stage_evidence_is_performance": False,
            "same_semantic_trial_cannot_be_recredited": True,
            "outcome_rules_frozen_before_scientific_campaign": True,
            "full_cost_and_strength_separate": True,
            "old_failure_evidence_retained_at_parent_commit": True,
        },
    }
    write(PATH, h)
    return h


def update(stage, candidate, kind, artifact):
    h = read(PATH) if PATH.exists() else initialize()
    assert stage not in [x["stage"] for x in h["stage_history"]]
    assert candidate["id"] not in h["candidates"]
    assert kind in (
        "scope",
        "literature",
        "derived",
        "numerically_checked",
        "implementation_verified",
        "review",
    )
    p = Path(artifact)
    assert p.is_file()
    c = dict(candidate)
    lineage = c.get("lineage", [])
    assert all(i in h["parent"]["candidates"] for i in lineage)
    prior = (
        0.25
        * sum(h["parent"]["candidates"][i]["log_priority"] for i in lineage)
        / max(1, len(lineage))
    )
    c["initial_log_priority"] = prior
    c["log_priority"] = prior
    c["prior_status"] = "explicit_context_transfer_heuristic"
    h["candidates"][c["id"]] = c
    normalize(h)
    eid = stage + ":" + sha(p)
    h["evidence"][eid] = {
        "kind": kind,
        "artifact": str(p.relative_to(ROOT)),
        "sha256": sha(p),
        "candidate": c["id"],
        "performance_credit": False,
    }
    h["stage_history"].append(
        {
            "stage": stage,
            "evidence": eid,
            "weights": {k: v["proposal_weight"] for k, v in h["candidates"].items()},
        }
    )
    write(PATH, h)
    write(D / "harness_snapshots" / (stage + ".json"), h)


def credit(candidate, context, raw_id_map, artifact, score, metrics):
    h = read(PATH)
    assert candidate in h["candidates"]
    required = {
        "plan_sha256",
        "binary_sha256",
        "scoring_sha256",
        "panel_sha256",
        "resource_estimand",
        "kind",
    }
    assert required <= set(context) and raw_id_map
    digest = lambda v: (
        isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
    )
    assert all(digest(v) for v in raw_id_map.values())
    assert all(digest(context[k]) for k in required if k.endswith("_sha256"))
    assert context["kind"] and context["resource_estimand"]
    ck = hashlib.sha256(
        json.dumps(context, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    keys = [ck + ":" + k for k in sorted(raw_id_map)]
    assert not any(k in h["components"] for k in keys), (
        "duplicate semantic trial in exact context"
    )
    assert math.isfinite(score)
    score = max(-1.0, min(1.0, score))
    eid = "empirical:" + hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    before = h["candidates"][candidate]["log_priority"]
    after = max(-4.0, min(4.0, before + score))
    seq = 1 + sum(v["kind"] == "empirical" for v in h["evidence"].values())
    h["evidence"][eid] = {
        "kind": "empirical",
        "empirical_sequence": seq,
        "candidate": candidate,
        "log_priority_before": before,
        "log_priority_after": after,
        "context": context,
        "raw_id_sha_map": raw_id_map,
        "artifact": str(Path(artifact).relative_to(ROOT)),
        "artifact_sha256": sha(artifact),
        "score": score,
        "metrics": metrics,
        "scope": "finite-context exploratory allocation; component count is not independent sample count",
    }
    for k in keys:
        h["components"][k] = eid
    h["candidates"][candidate]["log_priority"] = after
    normalize(h)
    write(PATH, h)
    return eid
