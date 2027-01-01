#!/usr/bin/env python3
"""Origin165 C02: Out-of-tree release build of mcts_demo165 and targeted tie162/tt Rust unit tests."""

import json
import os
import resource
import shutil
import subprocess
import time

import common165 as C
import engine165 as E


def run_timed(cmd, env):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    w0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=C.ROOT, env=env, capture_output=True, text=True)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    wall_s = time.perf_counter() - w0
    return p, cpu_s, wall_s


def main():
    env_b = dict(os.environ, CARGO_TARGET_DIR=str(E.RUN / "cargo_target165"))
    pb, b_cpu, b_wall = run_timed(
        ["cargo", "build", "--release", "--bin", "mcts_demo"], env_b
    )
    if pb.returncode != 0:
        print(pb.stdout)
        print(pb.stderr)
        raise SystemExit(pb.returncode)

    src_bin = E.RUN / "cargo_target165" / "release" / "mcts_demo"
    E.BINARY165.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_bin, E.BINARY165)
    bin_sha = E.sha(E.BINARY165)

    env_t = dict(os.environ, CARGO_TARGET_DIR=str(E.RUN / "cargo_target165_test"))
    pt, t_cpu, t_wall = run_timed(
        ["cargo", "test", "--bin", "mcts_demo", "tie162"], env_t
    )
    if pt.returncode != 0:
        print(pt.stdout)
        print(pt.stderr)
        raise SystemExit(pt.returncode)

    # Parse passed/failed count
    passed = failed = 0
    for line in pt.stdout.splitlines():
        if "test result:" in line:
            parts = line.split()
            for i, tok in enumerate(parts):
                if tok == "passed;" and i > 0:
                    passed += int(parts[i - 1])
                if tok == "failed;" and i > 0:
                    failed += int(parts[i - 1])

    rec = dict(
        schema="origin165_build_c02/v1",
        binary=str(E.BINARY165),
        sha256=bin_sha,
        bytes=E.BINARY165.stat().st_size,
        build_exit=pb.returncode,
        build_cpu_s=b_cpu,
        build_wall_s=b_wall,
        unit_test_exit=pt.returncode,
        unit_tests_passed=passed,
        unit_tests_failed=failed,
        unit_test_cpu_s=t_cpu,
        unit_test_wall_s=t_wall,
        total_engineering_cpu_s=b_cpu + t_cpu,
        total_engineering_wall_s=b_wall + t_wall,
        cost_scope="engineering build and unit test only; not science CPU",
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "native165" / "BUILD165.json", rec)
    print(
        "BUILD165_OK",
        bin_sha[:12],
        f"passed={passed}",
        f"failed={failed}",
        f"eng_cpu={rec['total_engineering_cpu_s']:.1f}s",
    )


if __name__ == "__main__":
    main()
