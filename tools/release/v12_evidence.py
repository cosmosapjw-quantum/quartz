"""Fail closed on incomplete virtual-clock comparisons and legacy approvals."""

import hashlib
import json
import math
from datetime import datetime, timezone

DECISIONS = (
    "move",
    "chosen_idx",
    "move_str",
    "root_value",
    "blocks",
    "sims_total",
    "visit_probs",
)
FAILED = {"c14", "c14_vs_v110"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def configured(reply, sha):
    require(
        reply.get("configured") is True
        and reply.get("evaluator_sha256") == sha
        and not {"error", "error_code"}.intersection(reply),
        "configure_prod failed",
    )


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate(row, sha, legal, clock="virtual", scope="search"):
    require(not {"error", "error_code", "timeout"}.intersection(row), "failed request")
    require(
        row.get("evaluator_loaded") is True and row.get("evaluator_sha256") == sha,
        "wrong evaluator",
    )
    require(
        row.get("clock") == clock and row.get("budget_scope") == scope, "clock/scope"
    )
    for field in ("chosen_idx", "move", "blocks", "sims_total"):
        require(type(row.get(field)) is int and row[field] >= 0, field)
    require(row["chosen_idx"] in legal, "illegal action")
    require(isinstance(row.get("move_str"), str) and row["move_str"], "missing move")
    require(finite(row.get("root_value")), "invalid root value")
    if clock == "wall":
        return
    visits = row.get("visit_probs")
    require(
        isinstance(visits, list) and 0 < len(visits) <= len(legal), "visit_probs length"
    )
    seen = set()
    for entry in visits:
        require(isinstance(entry, list) and len(entry) == 2, "sparse entry")
        idx, prob = entry
        require(type(idx) is int and idx in legal and idx not in seen, "visit index")
        require(finite(prob) and 0 <= prob <= 1, "probability")
        seen.add(idx)
    require(abs(math.fsum(v for _, v in visits) - 1) <= 1e-6, "visit sum")


def compare(expected, ref, cand, sha, masks):
    ids = set(expected)
    require(ids and len(ids) == len(expected) and ids == set(masks), "manifest")
    sides = []
    for rows in (ref, cand):
        indexed = dict(rows)
        require(len(indexed) == len(rows) and set(indexed) == ids, "pair coverage")
        for key, row in indexed.items():
            validate(row, sha, masks[key])
        sides.append(indexed)
    for key in expected:
        for field in DECISIONS:
            require(sides[0][key][field] == sides[1][key][field], f"{key}: {field}")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def withdrawals(lines, failure_sha, timestamp=None):
    events = []
    timestamp = timestamp or datetime.now(timezone.utc).isoformat()
    for line in lines:
        row = json.loads(line)
        tag = row["tag"]
        if tag not in FAILED:
            continue
        require(row["accepted_equivalence"] is True, "missing historical approval")
        event = dict(
            prev=events[-1]["event_id"] if events else None,
            ts_utc=timestamp,
            subject={"kind": "candidate", "id": "opt:history:" + tag},
            type="WITHDRAWN",
            refs=[digest(line)],
            evidence=[
                dict(path="history.jsonl", sha256=digest(line)),
                dict(path="gpu_ab_c14_vs_v110.json", sha256=failure_sha),
            ],
            reason="GPU Go mismatch under nested transitions",
        )
        event["event_id"] = digest(
            json.dumps(event, sort_keys=True, separators=(",", ":")).encode()
        )
        events.append(event)
    require(len(events) == 2, "incomplete C14 history")
    return events


def fold(lines, events, failure_sha):
    require(
        events and events == withdrawals(lines, failure_sha, events[0]["ts_utc"]),
        "missing or invalid withdrawal chain",
    )
    rows = [json.loads(line) for line in lines]
    tags = {r["tag"] for r in rows}
    require(len(tags) == len(rows) and FAILED <= tags, "ambiguous history")
    # Preserve CPU-only history separately from eligibility for new GPU rewards.
    return {
        r["tag"]: r["accepted_equivalence"] is True and r["tag"] not in FAILED
        for r in rows
    }
