"""Exact ordered stage proposal update; empirical events are recorded separately."""

import math, json
from common156 import D, read, write, checkpoint


def stage(
    stage_id,
    title,
    definition,
    lineage,
    status="derived",
    extra=(),
    before_checkpoint=None,
):
    assert before_checkpoint is None or callable(before_checkpoint)
    h = read(D / "MATHHARNESS156.json")
    cid = "N156-" + stage_id
    assert cid not in h["candidates"], cid
    parents = h["parent"]["candidates"]
    values = [parents[k].get("log_priority", 0.0) for k in lineage]
    prior = 0.25 * sum(values) / len(values) if values else 0.0
    h["candidates"][cid] = {
        "stage": stage_id,
        "name": title,
        "definition": definition,
        "lineage": lineage,
        "initial_log_priority": prior,
        "log_priority": prior,
        "status": status,
        "empirical_events": [],
        "scope": "new explicit construction relative to inspected corpus; not a global mathematical novelty claim",
    }
    n = len(h["candidates"])
    mx = max(x["log_priority"] for x in h["candidates"].values())
    z = sum(math.exp(x["log_priority"] - mx) for x in h["candidates"].values())
    for c in h["candidates"].values():
        c["proposal_weight"] = 0.2 / n + 0.8 * math.exp(c["log_priority"] - mx) / z
    h["stage_history"].append(
        {"stage": stage_id, "candidate": cid, "empirical_credit_added": False}
    )
    write(D / "MATHHARNESS156.json", h)
    # Final closure can now read the actually admitted twentieth candidate. A
    # callback failure preserves admission; diagnose and checkpoint directly,
    # rather than admitting the same candidate twice or inventing it in advance.
    if before_checkpoint is not None:
        before_checkpoint()
    if stage_id.startswith("C"):
        from hot_backup156 import checkpoint as hot_checkpoint

        return hot_checkpoint(stage_id, title, extra)
    return checkpoint(stage_id, title, extra)
