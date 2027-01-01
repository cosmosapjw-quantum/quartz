#!/usr/bin/env python3
"""Measure a whole waited research process tree without summing nested timers."""

from pathlib import Path
import json, os, resource, subprocess, sys, time
from common157 import D, ROOT, RUN, sha, write


def main():
    stage = sys.argv[1]
    args = sys.argv[2:]
    command = [str(ROOT / "venv/bin/python"), str(D / "research157.py"), stage, *args]
    if stage in ("external", "stream"):
        command = [str(ROOT / "venv/bin/python"), str(D / (stage + "157.py")), "run"]
    if stage == "harness":
        command = [
            str(ROOT / "venv/bin/python"),
            str(D / "harness157.py"),
            "update",
            *args,
        ]
    if stage in ("shadow", "coreset"):
        command = [
            str(ROOT / "venv/bin/python"),
            "-c",
            "import sys;sys.path.insert(0,"
            + repr(str(D))
            + ");import research157 as r,shadow157 as s;s."
            + ("run" if stage == "shadow" else "run_coreset")
            + "(r)",
        ]
    stamp = str(time.time_ns())
    out = RUN / "commands"
    out.mkdir(parents=True, exist_ok=True)
    log = out / (stage + "-" + stamp + ".log")
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    w0 = time.perf_counter_ns()
    c0 = time.process_time_ns()
    with log.open("x") as stream:
        proc = subprocess.run(
            command,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PATH": "/home/cosmosapjw/.cargo/bin:" + os.environ.get("PATH", ""),
            },
        )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {
        "schema": "origin157_whole_process_cost/v1",
        "stage": stage,
        "command": command,
        "cwd": str(ROOT),
        "exit_code": proc.returncode,
        "waited_tree_cpu_ns": round(
            ((after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime))
            * 1e9
        ),
        "wrapper_cpu_ns": time.process_time_ns() - c0,
        "wall_ns": time.perf_counter_ns() - w0,
        "max_rss_kib": after.ru_maxrss,
        "log": str(log),
        "log_sha256": sha(log),
        "launcher_sha256": sha(__file__),
        "scope": "full subprocess including cold imports; waited descendant accounting by OS; overlaps per-lane,fit,native timers; do not add them",
    }
    write(out / (stage + "-" + stamp + ".json"), result)
    print(json.dumps(result), flush=True)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
