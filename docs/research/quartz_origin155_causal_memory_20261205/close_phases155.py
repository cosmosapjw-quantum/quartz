#!/usr/bin/env python3
"""Execute the remaining frozen science phases once with persistent receipts."""

import argparse
import resource
import subprocess
import time

from common155 import D, PY, ROOT, RUN, env, sha, write


def execute(name):
    commands = {
        "cost1": [
            str(PY),
            str(D / "research155.py"),
            "cost",
            "--workers",
            "1",
            "--window",
            "1",
        ],
        "analysis_all": [str(PY), str(D / "analyze155.py"), "--windows", "2"],
        "closing_diagnostics": [str(PY), str(D / "closing_diagnostics155.py")],
    }
    logs = RUN / "phase_logs"
    logs.mkdir(exist_ok=True)
    receipt = logs / (name + ".receipt.json")
    out = logs / (name + ".stdout")
    err = logs / (name + ".stderr")
    assert not any(path.exists() for path in (receipt, out, err)), (
        "Existing phase evidence must not be overwritten"
    )
    ambient_sha = None
    if name == "cost1":
        ambient = logs / "cost1.ambient_before.json"
        table = subprocess.check_output(
            ["ps", "-eo", "pid,ppid,comm,pcpu,rss", "--sort=-pcpu"], text=True
        )
        write(
            ambient,
            {
                "observed_process_table_without_arguments": table.splitlines()[:25],
                "controlled_workers": 1,
                "scope": "All prior controlled jobs are quiescent. Other user jobs are observed, not stopped; no isolated-host claim.",
            },
        )
        ambient_sha = sha(ambient)
    command = commands[name]
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.perf_counter()
    print("PHASE155_START", name, flush=True)
    with out.open("wb") as stdout, err.open("wb") as stderr:
        result = subprocess.run(
            command, cwd=ROOT, env=env(), stdout=stdout, stderr=stderr
        )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    value = {
        "phase": name,
        "command": command,
        "exit_code": result.returncode,
        "wall_s": time.perf_counter() - started,
        "child_cpu_s": after.ru_utime
        + after.ru_stime
        - before.ru_utime
        - before.ru_stime,
        "child_cpu_scope": "Diagnostic phase process tree total; not added to individual all-in cells",
        "stdout_sha256": sha(out),
        "stderr_sha256": sha(err),
        "runner_sha256": sha(__file__),
    }
    if ambient_sha is not None:
        value["ambient_before_sha256"] = ambient_sha
    write(receipt, value)
    print("PHASE155_END", name, result.returncode, value["wall_s"], flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=("cost1", "analysis_all", "closing_diagnostics")
    )
    execute(parser.parse_args().phase)
