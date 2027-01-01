"""Origin151 proposal priorities: evidence types remain separate from performance inference."""

from pathlib import Path
import json, math, hashlib, sys
from common151 import D, ROOT, OD, BD, sha, read, write

PATH = D / "MATHHARNESS151.json"


def initialize():
    old = read(OD / "MATHHARNESS150.json")
    h = {
        "schema": "quartz-mathharness151/v1",
        "purpose": "auditable proposal allocation, not a statistical performance posterior",
        "legacy": {
            "path": str((OD / "MATHHARNESS150.json").relative_to(ROOT)),
            "sha256": sha(OD / "MATHHARNESS150.json"),
            "masses": old["masses"],
            "bank": old["bank"],
            "complete_history_preserved_by_reference": True,
        },
        "empirical_sources": {
            "interim150": {
                "path": str((BD / "RESULTS.json").relative_to(ROOT)),
                "sha256": sha(BD / "RESULTS.json"),
                "credit_unit": "opening cluster, not game/move/NN row",
            }
        },
        "policy": {
            "update": "log_priority <- clip(log_priority + bounded evidence score,-4,4); softmax; 0.2 uniform exploration mixture",
            "new_evidence_once": True,
            "stage_admission_score": 0.0,
            "statistical_credit_for_proofs_or_admission": 0,
            "historical_priority_is_not_posterior": True,
            "alias_null_censored_disputed": "excluded from winner performance credit; preserved as diagnostics",
        },
        "context_decisions": {
            "S5/native/Go": "downrank deployment; repair target/gradient imbalance, test fresh matched-search panel",
            "C3LI/NN7": "retain scoped promising search evidence; learning gain unresolved",
            "meta23/native_smallMLP": "NN saving does not establish CPU gain; use total cost",
            "Go/external": "preserve named scoring disagreement; do not fabricate common rule equivalence",
            "all/native": "match state/history/typed actions before causal comparison",
        },
        "candidates": {},
        "evidence_ledger": {},
        "stage_history": [],
    }
    write(PATH, h)
    return h


def update(stage, candidate, evidence_id, kind, artifact, score=0.0):
    h = read(PATH) if PATH.exists() else initialize()
    cid = candidate["id"]
    c = h["candidates"].setdefault(
        cid, dict(candidate, log_priority=0.0, first_stage=stage)
    )
    if evidence_id in h["evidence_ledger"]:
        raise ValueError("duplicate evidence credit " + evidence_id)
    p = Path(artifact)
    assert p.is_file()
    assert kind in (
        "scope",
        "literature",
        "derived",
        "numerically_checked",
        "implementation_verified",
        "empirical",
        "review",
    )
    score = max(-1.0, min(1.0, float(score)))
    c["log_priority"] = max(-4.0, min(4.0, c["log_priority"] + score))
    h["evidence_ledger"][evidence_id] = {
        "kind": kind,
        "artifact": str(p),
        "sha256": sha(p),
        "candidate": cid,
        "priority_score": score,
        "performance_credit": kind == "empirical",
    }
    cs = h["candidates"]
    den = sum(math.exp(v["log_priority"]) for v in cs.values())
    for v in cs.values():
        v["proposal_weight"] = 0.8 * math.exp(v["log_priority"]) / den + 0.2 / len(cs)
    h["stage_history"].append(
        {
            "stage": stage,
            "candidate": cid,
            "evidence": evidence_id,
            "weights": {k: v["proposal_weight"] for k, v in cs.items()},
        }
    )
    h["latest_stage"] = stage
    assert abs(sum(v["proposal_weight"] for v in cs.values()) - 1) < 1e-12
    write(PATH, h)
    write(D / "harness_snapshots" / (stage + ".json"), h)
    return h


if __name__ == "__main__":
    stage, cid, kind, artifact = sys.argv[1:5]
    cat = D / "CANDIDATES151.json"
    candidate = next(
        (x for x in read(cat).get("candidates", []) if x["id"] == cid),
        {"id": cid, "scope": "project-specific new application; see stage artifact"},
    )
    update(
        stage,
        candidate,
        stage + ":" + sha(artifact),
        kind,
        artifact,
        float(sys.argv[5]) if len(sys.argv) > 5 else 0.0,
    )


def apply_empirical(stage, cid, normalized_rows, source_paths):
    """Update scoped priorities from new paired components, never repeated game rows."""
    from outcomes151 import context_cards, proposal_signal, digest

    h = read(PATH)
    assert cid in h["candidates"]
    source_meta = [{"path": str(Path(p)), "sha256": sha(p)} for p in source_paths]
    event = digest(
        {
            "stage": stage,
            "candidate": cid,
            "rows": normalized_rows,
            "sources": source_meta,
        }
    )
    if event in h["evidence_ledger"]:
        return {"already_credited": True, "id": event}
    seen = h.setdefault("credited_components", {}).setdefault(cid, [])
    cards = context_cards(normalized_rows)
    signals = []
    families = {}
    for card in cards:
        sig = proposal_signal(card, seen)
        signals.append(
            {"scope": [card["family"], card["lane"], card["contrast"]], **sig}
        )
        if sig["new_components"]:
            families.setdefault(card["family"], []).append(sig["score"])
        seen.extend(x for x in sig["new_components"] if x not in seen)
    family_scores = {k: sum(v) / len(v) for k, v in families.items()}
    delta = sum(family_scores.values()) / len(family_scores) if family_scores else 0.0
    c = h["candidates"][cid]
    c["log_priority"] = max(-4.0, min(4.0, c["log_priority"] + delta))
    cs = h["candidates"]
    den = sum(math.exp(v["log_priority"]) for v in cs.values())
    for v in cs.values():
        v["proposal_weight"] = 0.8 * math.exp(v["log_priority"]) / den + 0.2 / len(cs)
    h["evidence_ledger"][event] = {
        "kind": "empirical",
        "performance_credit": bool(families),
        "sources": source_meta,
        "candidate": cid,
        "priority_score": delta,
        "family_scores": family_scores,
        "signals": signals,
        "interpretation": "fixed bounded heuristic; finite-panel identification intervals are not confidence intervals",
    }
    h.setdefault("empirical_updates", []).append(
        {"stage": stage, "event": event, "candidate": cid, "priority_delta": delta}
    )
    write(PATH, h)
    return h["evidence_ledger"][event]
