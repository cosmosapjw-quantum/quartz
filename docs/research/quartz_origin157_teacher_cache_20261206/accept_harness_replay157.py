#!/usr/bin/env python3
"""One actual C08 replay acceptance for the discovered JSON ordering defect.

The immutable first materialization is the cost/evidence authority. This
orchestration receipt reports a single later invocation separately. It does not
relabel a historical receipt's new_event_ids as new admissions on replay.
"""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import research157 as api


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open("x") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


def main():
    directory = api.RUN / "orchestration157"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "C08_REPLAY_STARTED157.json"
    result_path = directory / "C08_REPLAY_ACCEPTANCE157.json"
    if marker.exists() or result_path.exists():
        raise RuntimeError(
            "one-replay acceptance was already started; inspect retained receipts instead of repeating"
        )
    initial_receipt = read(api.D / "HARNESS_UPDATE157_C08.json")
    assert (
        initial_receipt["stage"] == "C08" and initial_receipt["status"] == "completed"
    )
    assert initial_receipt["current_candidates"] == 18
    assert (
        sha(api.D / "harness157.py") == initial_receipt["source"]["producer"]["sha256"]
    )
    snapshot = api.RUN / "harness157/updates" / initial_receipt["update_key"]
    artifacts = [
        api.D / "MATHHARNESS157.json",
        api.D / "MUTATIONS157.json",
        api.RUN / "harness157/ROBUST157.json",
        api.D / "HARNESS_UPDATE157_C08.json",
        api.D / "HARNESS_UPDATE157.json",
        api.RUN / "harness157/HARNESS_UPDATE157.json",
        api.RUN / "harness157/C08/HARNESS_UPDATE157.json",
        api.D / "C08.md",
        *[
            snapshot / name
            for name in (
                "MATHHARNESS157.json",
                "MUTATIONS157.json",
                "ROBUST157.json",
                "HARNESS_UPDATE157.json",
            )
        ],
    ]

    def state():
        h = read(api.D / "MATHHARNESS157.json")
        return {
            "sha256": {str(path): sha(path) for path in artifacts},
            "event_ids": sorted(h["evidence157"]),
            "semantic_atom_ids": sorted(h["components157"]),
            "pending_deferred_event_ids": sorted(h["pending_deferred_event_ids"]),
            "candidate_ids": sorted(h["candidates"]),
            "first_materialization_cost": read(api.D / "HARNESS_UPDATE157_C08.json")[
                "first_materialization_cost"
            ],
        }

    before = state()
    command = [sys.executable, str(api.D / "launch157.py"), "harness", "--stage", "C08"]
    start = time.time_ns()
    write_new(
        marker,
        {
            "schema": "origin157_actual_replay_start/v1",
            "stage": "C08",
            "start_time_ns": start,
            "command": command,
            "producer_sha256": sha(__file__),
            "before": before,
            "scientific_campaign_rerun": False,
            "allowed_stage_replay_count": 1,
        },
    )
    log_path = directory / "C08_REPLAY157.log"
    with log_path.open("x") as log:
        process = subprocess.run(
            command, cwd=api.ROOT, stdout=log, stderr=subprocess.STDOUT
        )
    after = state()
    new_events = sorted(set(after["event_ids"]) - set(before["event_ids"]))
    removed_events = sorted(set(before["event_ids"]) - set(after["event_ids"]))
    changed = [
        path
        for path in before["sha256"]
        if before["sha256"][path] != after["sha256"][path]
    ]
    success = process.returncode == 0 and before == after
    result = {
        "schema": "origin157_actual_replay_acceptance/v1",
        "status": "passed" if success else "failed",
        "stage": "C08",
        "purpose": "close the observed derived-event-list JSON ordering defect on the actual materialized panel",
        "start_time_ns": start,
        "end_time_ns": time.time_ns(),
        "command": command,
        "returncode": process.returncode,
        "producer_sha256": sha(__file__),
        "harness_source_sha256": sha(api.D / "harness157.py"),
        "before": before,
        "after": after,
        "changed_artifact_paths": changed,
        "new_event_ids": new_events,
        "removed_event_ids": removed_events,
        "new_event_count": len(new_events),
        "removed_event_count": len(removed_events),
        "semantic_atom_count_before": len(before["semantic_atom_ids"]),
        "semantic_atom_count_after": len(after["semantic_atom_ids"]),
        "new_empirical_credit": 0 if before == after else None,
        "first_materialization_cost_preserved": before["first_materialization_cost"]
        == after["first_materialization_cost"],
        "historical_creation_receipt_preserved": not changed,
        "replay_cost_authority": "separate launch157 command receipt; first materialization cost is not overwritten",
        "scientific_campaign_rerun": False,
        "log": {
            "path": str(log_path),
            "sha256": sha(log_path),
            "bytes": log_path.stat().st_size,
        },
    }
    write_new(result_path, result)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "stage",
                    "returncode",
                    "changed_artifact_paths",
                    "new_event_count",
                    "removed_event_count",
                    "semantic_atom_count_before",
                    "semantic_atom_count_after",
                    "new_empirical_credit",
                    "first_materialization_cost_preserved",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not success:
        raise RuntimeError(
            "C08 replay acceptance failed; preserve the materialization and receipts for diagnosis"
        )


if __name__ == "__main__":
    main()
