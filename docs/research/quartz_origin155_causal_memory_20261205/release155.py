#!/usr/bin/env python3
"""Bind completed implementation evidence before the Origin155 science launch."""

from common155 import D, ROOT, RUN, git, read, sha, write
import research155 as R


def release():
    plan = R.guard(False)
    implementation = read(D / "IMPLEMENTATION_MANIFEST155.json")
    science_sources = (
        "research155.py",
        "gate155.py",
        "fit155.py",
        "guard_math155.py",
        "external155.py",
        "asset_snapshot155.py",
    )
    for name in science_sources:
        assert sha(D / name) == implementation["sources"][name], name
    for name, digest in implementation["native_sources"].items():
        assert sha(ROOT / name) == digest, name
    assert sha(R.BINARY) == implementation["binary_sha256"]

    driver = read(D / "DRIVER_VALIDATION155.json")
    assert driver["exit_code"] == 0 and driver["tests"] == 41
    for name, digest in driver["source_sha256"].items():
        assert sha(D / name) == digest, name
    fitting = read(D / "FIT_VERIFICATION155.json")
    assert fitting["test_counts"]["green03_passed"] == 22
    assert fitting["test_runs"]["green03"]["exit_code"] == 0
    for name, digest in fitting["sources"].items():
        assert sha(D / name) == digest, name
    assert (
        sha(D / "FIT_VERIFICATION155.json") == implementation["fit_verification_sha256"]
    )
    assert sha(D / "IMPLEMENTATION_REVIEW155.md") == implementation["review_sha256"]
    assert (
        sha(D / "IMPLEMENTATION_REVIEW_EOF_BIND155.json")
        == implementation["review_eof_bind_sha256"]
    )
    review = read(D / "IMPLEMENTATION_REVIEW_CLOSURE155.json")
    assert review["status"] == "closed_no_remaining_scoped_implementation_blocker"
    native = read(D / "NATIVE_VERIFICATION155.json")
    assert all(row["exit_code"] == 0 for row in native["commands"])
    assert native["binary_sha256"] == plan["binary_sha256"]
    for name, digest in native["source_sha256"].items():
        assert sha(ROOT / "src/mcts" / name) == digest
    parity = read(D / "NATIVE_PARITY155.json")
    assert parity["exit_code"] == 0 and parity["binary_sha256"] == plan["binary_sha256"]
    external = read(D / "EXTERNAL_IMPLEMENTATION155.json")
    assert external["test_exit_code"] == 0
    assert sha(D / "external155.py") == implementation["sources"]["external155.py"]
    assert (
        read(D / "EXTERNAL_RUNTIME_PROBE155.json")["status"]
        == "IMPLEMENTATION_VERIFIED"
    )

    gates = read(D / "GATE_TRAINING155.json")
    assert gates["actual_fits"] == 2 and gates["actual_updates"] == 1024
    assert (
        gates["planned_pairs"]
        == gates["active_pairs"] + gates["terminal_no_admission_pairs"]
        == 3680
    )
    assert gates["acquisitions_sha256"] == plan["gate_acquisition_manifest_sha256"]
    for label, path in (("G", "GATE155.json"), ("C", "BLIND155.json")):
        fit = gates["models"][label]
        assert fit["status"] == "completed" and fit["updates"] == 512
        assert fit["artifact_sha256"] == sha(RUN / "gate155" / path)
        assert fit["gradient_archive"]["sha256"] == sha(
            RUN / fit["gradient_archive"]["path"]
        )
    smoke = read(D / "DRIVER_SMOKE155.json")
    assert (
        smoke["status"] == "implementation_verified"
        and smoke["preplan_fixture"] is False
    )
    assert smoke["plan_sha256"] == sha(R.PLAN) and smoke["binary_sha256"] == sha(
        R.BINARY
    )
    assert {row["lane"] for row in smoke["lanes"]} == set(R.lanes())
    assert all(
        row["fixed_logical_all_five_equal"]
        and row["old153_equal"]
        and row["native_process"]["exit_code"] == 0
        for row in smoke["lanes"]
    )
    for phase in ("gate_acquire", "gate_train", "prepare", "smoke"):
        receipt = read(RUN / "phase_logs" / (phase + ".receipt.json"))
        assert receipt["exit_code"] == 0, phase
        for stream in ("stdout", "stderr"):
            assert (
                sha(RUN / "phase_logs" / (phase + "." + stream))
                == receipt[stream + "_sha256"]
            )

    names = [
        "IMPLEMENTATION_MANIFEST155.json",
        "DRIVER_VALIDATION155.json",
        "FIT_VERIFICATION155.json",
        "IMPLEMENTATION_REVIEW155.md",
        "IMPLEMENTATION_REVIEW_CLOSURE155.json",
        "IMPLEMENTATION_REVIEW_EOF_BIND155.json",
        "NATIVE_VERIFICATION155.json",
        "NATIVE_PARITY155.json",
        "EXTERNAL_IMPLEMENTATION155.json",
        "EXTERNAL_RUNTIME_PROBE155.json",
        "PANEL_INTEGRATION155.json",
        "GATE_TRAINING155.json",
        "DRIVER_SMOKE155.json",
    ]
    result = {
        "schema": "origin155_scientific_release/v1",
        "scientific_data": True,
        "source_commit": git("rev-parse", "HEAD"),
        "plan_sha256": sha(R.PLAN),
        "binary_sha256": sha(R.BINARY),
        "release_driver_sha256": sha(__file__),
        "science_sources": {name: sha(D / name) for name in science_sources},
        "evidence": {name: sha(D / name) for name in names},
        "scope": "Authorizes execution of frozen finite pilot; no performance or broad CI conclusion",
        "quiet_cost_window": "No other controlled Quartz job during either serial cost window; unrelated host load is recorded, not presumed absent",
    }
    dest = D / "RELEASE155.json"
    if dest.exists():
        old = read(dest)
        assert all(old[k] == v for k, v in result.items() if k != "source_commit")
    else:
        write(dest, result)
    R.guard()
    print("RELEASE155", sha(dest), flush=True)


if __name__ == "__main__":
    release()
