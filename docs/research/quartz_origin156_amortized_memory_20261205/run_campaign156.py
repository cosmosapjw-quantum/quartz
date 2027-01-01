#!/usr/bin/env python3
"""Serial phase coordinator; bounded workers inside teacher/fit/game phases."""

from pathlib import Path
import sys
from common156 import D, ROOT, RUN, read, write, sha
import prepare_science156 as P


def main():
    import research156 as R

    R.guard()
    P.OPS = ROOT.parent / "quartz_origin156_operations_20261205" / "campaign"
    # Timed windows are sequential and have no other controlled build/fit/game
    # job. Host-load observations explicitly retain the ambient limitation.
    steps = [
        ("teachers", [D / "research156.py", "teachers", "--workers", "2"]),
        ("students", [D / "research156.py", "fit", "--workers", "2"]),
        (
            "cost_window0",
            [D / "research156.py", "cost", "--window", "0", "--workers", "1"],
        ),
        (
            "binding_window0",
            [D / "research156.py", "binding_cost", "--window", "0", "--workers", "1"],
        ),
        (
            "cost_window1",
            [D / "research156.py", "cost", "--window", "1", "--workers", "1"],
        ),
        (
            "binding_window1",
            [D / "research156.py", "binding_cost", "--window", "1", "--workers", "1"],
        ),
        ("native_games", [D / "research156.py", "games", "--workers", "2"]),
        ("external_games", [D / "external156.py", "--run"]),
        ("external_audit", [D / "external156.py", "--audit"]),
        ("external_summary", [D / "external156.py", "--summarize"]),
    ]
    receipts = [P.execute(name, args) for name, args in steps]
    result = {
        "schema": "origin156_completed_campaign/v1",
        "status": "processes_completed",
        "plan_sha256": sha(R.PLAN),
        "source_sha256": sha(__file__),
        "steps": receipts,
        "scientific_outcomes": "pending raw reconciliation; successful coordinator is not improvement evidence",
    }
    write(D / "CAMPAIGN156.json", result)
    print("CAMPAIGN156_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
