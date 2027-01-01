#!/usr/bin/env python3
"""Admit a pending stage so its own empirical update precedes publication.

Uses the existing common157 pending-stage path. A pending admission is not a
published/completed stage; checkpoint remains responsible for all identities,
backup readback, commit/push and duplicate-bundle retirement.
"""

import datetime, json, math, shutil, sys
import common157 as c


def begin(stage, note):
    assert c.git("branch", "--show-current") == c.BRANCH
    order = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
    ledger = c.D / "STAGES157.jsonl"
    rows = [json.loads(x) for x in ledger.read_text().splitlines()]
    publications = [
        json.loads(x)
        for x in (c.BACKUP / "PUBLICATION157.jsonl").read_text().splitlines()
    ]
    assert [x["stage"] for x in rows] == order[: len(rows)]
    if rows[-1]["stage"] == stage:
        assert (
            stage not in {x["stage"] for x in publications} and rows[-1]["note"] == note
        )
        return
    assert stage == order[len(rows)] and publications[-1]["stage"] == rows[-1]["stage"]
    candidate = c.read(c.D / "CANDIDATES157.json")[stage]
    h = c.read(c.D / "MATHHARNESS157.json")
    cid = "N157-" + stage
    assert cid not in h["candidates"] and (c.D / (stage + ".md")).exists()
    parents = [
        h["parent"]["candidates"][k].get("log_priority", 0.0)
        for k in candidate.get("lineage", [])
        if k in h["parent"]["candidates"]
    ]
    prior = 0.25 * sum(parents) / len(parents) if parents else 0.0
    h["candidates"][cid] = {
        "stage": stage,
        **candidate,
        "empirical_events": [],
        "initial_log_priority": prior,
        "log_priority": prior,
    }
    m = max(x["log_priority"] for x in h["candidates"].values())
    den = sum(math.exp(x["log_priority"] - m) for x in h["candidates"].values())
    n = len(h["candidates"])
    for x in h["candidates"].values():
        x["proposal_weight"] = 0.2 / n + 0.8 * math.exp(x["log_priority"] - m) / den
    c.write(c.D / "MATHHARNESS157.json", h)
    shutil.copyfile(c.BACKUP / "PUBLICATION157.jsonl", c.D / "PUBLICATION157.jsonl")
    with ledger.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "stage": stage,
                    "note": note,
                    "candidate": cid,
                    "artifact_sha256": c.sha(c.D / (stage + ".md")),
                    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "admission": "pending_empirical_update_before_publication",
                }
            )
            + "\n"
        )
    anchors = json.loads((c.P156 / "DRIFT156.jsonl").read_text().splitlines()[0])[
        "anchors"
    ]
    with (c.D / "DRIFT157.jsonl").open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "stage": stage,
                    "anchors": anchors,
                    "protected_bytes": "checkpoint_must_verify_before_publication",
                    "mission": "root decision quality per complete compute; ordinary interior PUCT; native multi-rule games",
                    "application": "identity-qualified evidence update and useful component mutations",
                    "P2_status": "original30%NN+NI target remains unpromoted",
                }
            )
            + "\n"
        )
    print(json.dumps({"pending_stage": stage, "candidates": n, "published": False}))


if __name__ == "__main__":
    begin(sys.argv[1], sys.argv[2])
