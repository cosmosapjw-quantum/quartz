#!/usr/bin/env python3
"""Execute the frozen Origin156 readiness DAG, preserving every failed prefix."""

from pathlib import Path
import datetime
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from common156 import D, ROOT, RUN, PY, read, write, sha, env

OPS = ROOT.parent / "quartz_origin156_operations_20261205" / "preparation"


def input_identity(name):
    """Bind retries to actual code and relevant completed upstream artifacts."""
    sources = [
        "common156.py",
        "research156.py",
        "gate156.py",
        "fit156.py",
        "external156.py",
        "asset_snapshot156.py",
        "prepare_science156.py",
        "run_campaign156.py",
        "EXECUTION_CONTRACT156.json",
        "NUMERICS156.md",
        "HARNESS_RULES156.json",
        "harness156.py",
    ]
    paths = [D / n for n in sources] + [
        RUN / "mcts_demo156",
        ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py",
        ROOT / "docs/research/quartz_origin154_cpu_memory_20261205/PLAN154.json",
    ]
    campaign = name in {
        "teachers",
        "students",
        "cost_window0",
        "cost_window1",
        "binding_window0",
        "binding_window1",
        "native_games",
        "external_games",
        "external_audit",
        "external_summary",
    }
    model_users = {
        "calibration",
        "fixture_probe",
        "dual_player",
        "gate_acquisition",
        "gate_training",
        "plan",
        "trained_gate_probe",
        "external_plan",
    }
    if name in model_users or campaign:
        paths += [D / "FROZEN_MODELS156.json"]
        paths += sorted((RUN / "frozen_models").glob("*.bin")) + sorted(
            (RUN / "epoch_models").glob("*.bin")
        )
    if name == "panel":
        paths += sorted((RUN / "parent_panels").glob("*.json"))
    if name not in {"models", "assets", "panel"}:
        paths += [RUN / "learning156/PANEL156.json"]
    if (
        name
        in {
            "fixture_probe",
            "dual_player",
            "gate_acquisition",
            "gate_training",
            "plan",
            "trained_gate_probe",
            "external_plan",
        }
        or campaign
    ):
        paths += [RUN / "budget156/CALIBRATION156.json"]
    if name == "gate_training":
        paths += [RUN / "gate156/ACQUISITIONS156.json"]
    if name in {"plan", "trained_gate_probe", "external_plan"} or campaign:
        paths += [
            RUN / "gate156" / x
            for x in (
                "GATE156.json",
                "TRACE156.json",
                "BLIND156.json",
                "ACQUISITIONS156.json",
            )
        ]
    if name in {"trained_gate_probe", "external_plan"} or campaign:
        paths += [D / "PLAN156.json"]
    if campaign:
        paths += [D / "RELEASE156.json"]
    if name == "students":
        paths += sorted((RUN / "learning156/teachers").glob("*.json"))
    if name == "native_games":
        paths += sorted((RUN / "learning156/models").rglob("*.bin")) + sorted(
            (RUN / "learning156/models").rglob("*.fit.json")
        )
    if name in {
        "absolute_assets",
        "runtime_assets",
        "external_plan",
        "external_games",
        "external_audit",
        "external_summary",
    }:
        paths += [
            D / "ASSET_MATERIALIZATION156.json",
            RUN / "external_assets/ASSET_BACKUP154.json",
        ]
    if name in {"external_games", "external_audit", "external_summary"}:
        paths += [RUN / "external156/PLAN.json"]
    return {str(p): sha(p) for p in paths}


def host_context():
    return {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "logical_cpus": os.cpu_count(),
        "load_average": list(os.getloadavg()),
        "scope": "point observations; unrelated host work is not controlled and host idleness is not asserted",
    }


def execute(name, args):
    OPS.mkdir(parents=True, exist_ok=True)
    receipt = OPS / (name + ".json")
    command = [str(PY), "-B", *map(str, args)]
    inputs = input_identity(name)
    if receipt.exists():
        old = read(receipt)
        assert old["command"] == command and old["returncode"] == 0, (
            "failed prefix requires explicit diagnosis"
        )
        assert old["input_sha256_after"] == old["input_sha256"] == inputs, (
            "historical receipt has changed or unstable code/input bytes"
        )
        assert sha(OPS / old["log"]) == old["log_sha256"]
        return old
    log = OPS / (name + ".log")
    assert not log.exists(), "unreceipted attempt preserved for diagnosis"
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    host = host_context()
    print("PREP156_START", name, flush=True)
    with log.open("wb") as stream:
        proc = subprocess.run(
            command, cwd=ROOT, env=env(), stdout=stream, stderr=subprocess.STDOUT
        )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {
        "schema": "origin156_preparation_step/v1",
        "name": name,
        "command": command,
        "returncode": proc.returncode,
        "log": log.name,
        "log_sha256": sha(log),
        "input_sha256": inputs,
        "input_sha256_after": input_identity(name),
        "wall_ns": time.perf_counter_ns() - w0,
        "coordinator_cpu_ns": time.process_time_ns() - c0,
        "child_cpu_ns": round(
            1e9 * (after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime)
        ),
        "host_before": host,
        "host_after": host_context(),
    }
    write(receipt, result)
    print("PREP156_DONE", name, proc.returncode, result["wall_ns"], flush=True)
    assert proc.returncode == 0, (name, str(log))
    assert result["input_sha256_after"] == inputs, "input changed during phase"
    return result


def dual_player_probe():
    import research156 as R
    import gate156

    results = []
    for family in ("tictactoe", "go", "chess"):
        lane = next(x for x in R.lanes() if R.family(x) == family)
        root = R.roots(lane, "calibration")[0]
        players = {}
        life = {}
        operations = []
        try:
            for player in (1, -1):
                n = R.Native(RUN / "driver_smoke156" / f"dual-{lane}-{player}.jsonl")
                players[player] = n
                state = n.open(
                    lane, root["history"], root["initial_options"], features=True
                )
                R.L.same_state(state, root["state"])
            for ply in range(4):
                if state["terminal"]:
                    break
                player = state["current_player"]
                n = players[player]
                query = n.search(
                    "cpu_trace_memory156",
                    R.frozen_model(lane),
                    2,
                    R.seed("dual-probe", lane, ply),
                    resource="fixed_logical",
                    gate_path=gate156.fixture(True),
                )
                states = [
                    p.step(query["chosen"]["move_id"], features=True)
                    for p in players.values()
                ]
                R.L.same_state(*states)
                operations.append({"player": player, "query": query})
                state = states[0]
            for n in players.values():
                binds = [x for x in n.operations if x["request"]["cmd"] == "bind156"]
                assert len(binds) <= 1
        finally:
            for player, n in players.items():
                life[str(player)] = n.close()
        assert all(x["exit_code"] == 0 for x in life.values())
        results.append({"lane": lane, "operations": operations, "processes": life})
    write(
        D / "DUAL_PLAYER_PROBE156.json",
        {
            "status": "implementation_verified",
            "scope": "three native rule families, up to four plies; two independent sessions advance the same typed moves",
            "binary_sha256": sha(R.BINARY),
            "driver_sha256": sha(R.__file__),
            "results": results,
        },
    )


def prepare():
    from research156 import BINARY, PLAN

    assert BINARY.is_file()
    steps = [
        ("models", [D / "research156.py", "copy_models"]),
        ("assets", [D / "asset_snapshot156.py", "--adopt"]),
        ("panel", [D / "research156.py", "panel"]),
        ("calibration", [D / "research156.py", "calibrate"]),
        ("fixture_probe", [D / "research156.py", "probe"]),
        ("dual_player", [Path(__file__), "--dual-player"]),
        ("gate_acquisition", [D / "gate156.py", "acquire"]),
        ("gate_training", [D / "gate156.py", "train"]),
        ("plan", [D / "research156.py", "prepare"]),
        ("trained_gate_probe", [D / "research156.py", "smoke"]),
        (
            "absolute_assets",
            [
                D / "asset_snapshot156.py",
                "--probe-original",
                "--output-dir",
                RUN / "external_probe156/absolute",
            ],
        ),
        (
            "runtime_assets",
            [
                D / "asset_snapshot156.py",
                "--probe",
                "--output-dir",
                RUN / "external_probe156/runtime",
                "--ambient-python",
                PY,
            ],
        ),
        ("external_plan", [D / "external156.py", "--prepare"]),
    ]
    receipts = [execute(name, args) for name, args in steps]
    # Release is written only after the actual protocol/model/engine processes
    # returned successfully. It makes no scientific improvement assertion.
    for name in (
        "DRIVER_PROBE156.json",
        "DUAL_PLAYER_PROBE156.json",
        "DRIVER_SMOKE156.json",
    ):
        assert read(D / name)["status"] == "implementation_verified"
    result = {
        "schema": "origin156_scientific_release/v1",
        "scientific_data": True,
        "status": "implementation_verified_for_frozen_campaign",
        "plan_sha256": sha(PLAN),
        "binary_sha256": sha(BINARY),
        "preparation_source_sha256": sha(__file__),
        "steps": receipts,
        "host_context": host_context(),
        "performance_claim": False,
    }
    target = D / "RELEASE156.json"
    assert not target.exists(), "release already exists"
    write(target, result)
    print("SCIENCE156_RELEASED", sha(target), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--dual-player"]:
        dual_player_probe()
    else:
        assert not sys.argv[1:]
        prepare()
