"""Evidence-typed research allocation; weights are not strength probabilities."""

import math
from common152 import *

PATH = D / "MATHHARNESS152.json"


def normalize(h):
    bank = h["candidates"]
    if not bank:
        return
    m = max(x["log_priority"] for x in bank.values())
    den = sum(math.exp(x["log_priority"] - m) for x in bank.values())
    n = len(bank)
    for x in bank.values():
        x["proposal_weight"] = 0.8 * math.exp(x["log_priority"] - m) / den + 0.2 / n
    assert abs(sum(x["proposal_weight"] for x in bank.values()) - 1) < 1e-12


def initialize():
    old = read(PD / "MATHHARNESS151.json")
    h = {
        "schema": "quartz-mathharness152/v2",
        "purpose": "current-generation research proposal allocation; not a probability of strength superiority",
        "prior151": {
            "path": str(PD / "MATHHARNESS151.json"),
            "sha256": sha(PD / "MATHHARNESS151.json"),
            "candidates": old["candidates"],
            "legacy": old["legacy"],
            "context_decisions": old["context_decisions"],
        },
        "previous_results": {
            "path": str(PD / "RESULTS151.json"),
            "sha256": sha(PD / "RESULTS151.json"),
        },
        "candidates": {},
        "evidence_ledger": {},
        "stage_history": [],
        "empirical_components": {},
        "context_archive": {},
        "contracts": {
            "all_prior_candidates_retained": True,
            "new_strength_credit_once_per_semantic_context": True,
            "cost": "CPU/wall/physical evaluators/memory operations retained separately",
            "identity": "history/state/evaluator/schema/version distinct; stale empirical statistics never exact evidence",
            "stage_admission_is_performance": False,
            "proposal_floor": 0.2,
            "current_generation_separate_from_preserved_prior": True,
        },
    }
    write(PATH, h)
    return h


def update(stage, candidate, kind, artifact, score=0.0):
    h = read(PATH) if PATH.exists() else initialize()
    assert kind in (
        "scope",
        "literature",
        "derived",
        "numerically_checked",
        "implementation_verified",
        "review",
    )
    if any(x["stage"] == stage for x in h["stage_history"]):
        raise ValueError("stage weights already updated")
    p = Path(artifact)
    assert p.is_file()
    eid = stage + ":" + sha(p)
    if eid in h["evidence_ledger"]:
        raise ValueError("duplicate stage evidence")
    c = h["candidates"].setdefault(
        candidate["id"], dict(candidate, log_priority=0.0, first_stage=stage)
    )
    if not math.isfinite(float(score)):
        raise ValueError("nonfinite priority")
    score = max(-1.0, min(1.0, float(score)))
    c["log_priority"] = max(-4.0, min(4.0, c["log_priority"] + score))
    normalize(h)
    h["schema"] = "quartz-mathharness152/v2"
    h["evidence_ledger"][eid] = {
        "candidate": c["id"],
        "kind": kind,
        "artifact": str(p),
        "sha256": sha(p),
        "priority_score": score,
        "performance_credit": False,
    }
    h["stage_history"].append(
        {
            "stage": stage,
            "candidate": c["id"],
            "evidence": eid,
            "weights": {k: v["proposal_weight"] for k, v in h["candidates"].items()},
        }
    )
    h["latest_stage"] = stage
    write(PATH, h)
    write(D / "harness_snapshots" / (stage + ".json"), h)
    return h


def context_key(context):
    return hashlib.sha256(
        json.dumps(
            context, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def credit(stage, candidate_id, context, components, artifact, score, metrics):
    """Credit fresh authenticated raw components once in an exact semantic context.

    The caller validates source SHA/model aliases/outcome semantics; this function
    refuses duplicate context components and preserves the complete evidence scope.
    """
    h = read(PATH)
    assert candidate_id in h["candidates"]
    if not context or not components:
        raise ValueError("empirical credit requires context and raw components")
    if len(set(components)) != len(components):
        raise ValueError("duplicate raw components")
    if not math.isfinite(float(score)):
        raise ValueError("nonfinite empirical priority")
    p = Path(artifact)
    assert p.is_file()
    ck = context_key(context)
    keys = [ck + ":" + x for x in sorted(components)]
    used = h.setdefault("empirical_components", {})
    if any(k in used for k in keys):
        raise ValueError("same semantic evidence already credited")
    eid = "empirical:" + hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    assert eid not in h["evidence_ledger"]
    score = max(-1.0, min(1.0, float(score)))
    c = h["candidates"][candidate_id]
    c["log_priority"] = max(-4.0, min(4.0, c["log_priority"] + score))
    normalize(h)
    record = {
        "stage": stage,
        "candidate": candidate_id,
        "kind": "empirical",
        "performance_credit": True,
        "context": context,
        "context_key": ck,
        "raw_components": sorted(components),
        "artifact": str(p),
        "artifact_sha256": sha(p),
        "priority_score": score,
        "metrics": metrics,
        "meaning": "descriptive finite-context research allocation, not independent trial count or posterior strength",
    }
    h["evidence_ledger"][eid] = record
    for k in keys:
        used[k] = eid
    h.setdefault("context_archive", {}).setdefault(candidate_id, {})[eid] = record
    write(PATH, h)
    return record
