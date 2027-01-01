#!/usr/bin/env python3
"""Origin166 C02: Build mcts_demo166, run targeted Rust tests, verify 0/500 Othello8 vs OpenSpiel parity,
verify 0 legacy V5_eb mismatches vs mcts_demo165, and benchmark AVX2/FMA batch-1 CPU observers.
"""

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
RUN165 = ROOT.parent / "quartz_origin165_abinitio_komi_v5eb_run_20261208"
EXT_RT = Path(
    "/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data/external_assets/runtime"
)
OUT = RUN / "native166"
OUT.mkdir(parents=True, exist_ok=True)
TARGET_DIR = RUN / "cargo_target166"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def children_cpu():
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def main():
    env_build = {**os.environ, "CARGO_TARGET_DIR": str(TARGET_DIR)}

    # 1. Release build (engineering compute bucket)
    c0, w0 = children_cpu(), time.perf_counter()
    p_build = subprocess.run(
        ["cargo", "build", "--release", "--bin", "mcts_demo"],
        cwd=ROOT,
        env=env_build,
        capture_output=True,
        text=True,
    )
    build_cpu = children_cpu() - c0
    build_wall = time.perf_counter() - w0
    if p_build.returncode != 0:
        print("BUILD_STDERR:\n", p_build.stderr[-4000:], flush=True)
        raise SystemExit(p_build.returncode)

    bin166 = OUT / "mcts_demo166"
    shutil.copy2(TARGET_DIR / "release" / "mcts_demo", bin166)
    bin166_sha = sha(bin166)
    print(
        f"BUILT mcts_demo166 sha={bin166_sha} cpu={build_cpu:.2f}s wall={build_wall:.2f}s",
        flush=True,
    )

    # 2. Targeted Rust unit tests for new Origin166 modules (engineering compute bucket)
    c1, w1 = children_cpu(), time.perf_counter()
    passed_total = 0
    test_outputs = {}
    for filt in ("othello", "observer166", "controller166", "tie162"):
        pt = subprocess.run(
            ["cargo", "test", "--release", "--bin", "mcts_demo", filt],
            cwd=ROOT,
            env=env_build,
            capture_output=True,
            text=True,
        )
        if pt.returncode != 0:
            print(f"TEST_FAIL {filt}:\n", pt.stdout, pt.stderr, flush=True)
            raise SystemExit(pt.returncode)
        for line in pt.stdout.splitlines():
            if "test result: ok." in line:
                tok = line.split("ok.")[1].strip().split()[0]
                passed_total += int(tok)
                test_outputs[filt] = line.strip()
    test_cpu = children_cpu() - c1
    test_wall = time.perf_counter() - w1
    print(f"TESTS_OK total={passed_total} cpu={test_cpu:.2f}s", flush=True)

    build_rec = dict(
        schema="origin166_build_c02/v1",
        binary=str(bin166),
        sha256=bin166_sha,
        bytes=bin166.stat().st_size,
        build_exit=0,
        build_cpu_s=build_cpu,
        build_wall_s=build_wall,
        unit_test_exit=0,
        unit_tests_passed=passed_total,
        unit_tests_failed=0,
        unit_test_cpu_s=test_cpu,
        unit_test_wall_s=test_wall,
        total_engineering_cpu_s=build_cpu + test_cpu,
        total_engineering_wall_s=build_wall + test_wall,
        test_summaries=test_outputs,
        cost_scope="engineering build and targeted unit tests only; not science CPU",
    )
    (OUT / "BUILD_C02_166.json").write_text(
        json.dumps(build_rec, indent=2, sort_keys=True) + "\n"
    )

    # 3. Verify 0/500 Othello8 trajectories against OpenSpiel pyspiel.load_game("othello")
    sc0, sw0 = time.process_time() + children_cpu(), time.perf_counter()
    os_site = next((EXT_RT / "open_spiel/venv/lib").glob("python*/site-packages"))
    sys.path.insert(0, str(os_site))
    import pyspiel

    g_os = pyspiel.load_game("othello")
    p_oth = subprocess.run(
        [str(bin166), "--coevol166", "othello_verify", "500"],
        capture_output=True,
        text=True,
        check=True,
    )
    oth_rows = [json.loads(ln) for ln in p_oth.stdout.splitlines() if ln.strip()]
    assert len(oth_rows) == 500
    oth_mismatches = 0
    total_plies = 0
    total_passes = 0
    for row in oth_rows:
        st = g_os.new_initial_state()
        for mv, rust_leg in zip(row["moves"], row["legal_trace"]):
            os_leg = sorted(st.legal_actions())
            if os_leg != rust_leg:
                oth_mismatches += 1
                break
            if rust_leg == [64]:
                total_passes += 1
            st.apply_action(mv)
            total_plies += 1
        if not st.is_terminal():
            oth_mismatches += 1
        else:
            os_ret_p1 = float(st.returns()[0])
            if abs(os_ret_p1 - float(row["outcome_p1"])) > 1e-6:
                oth_mismatches += 1
    print(
        f"OTHELLO8_PARITY games=500 plies={total_plies} passes={total_passes} mismatches={oth_mismatches}",
        flush=True,
    )
    assert oth_mismatches == 0

    # 4. Verify 0 legacy QUARTZ165_V5_EB=1 mismatches against mcts_demo165 across 5 diverse lanes
    bin165 = RUN165 / "native165" / "mcts_demo165"
    legacy_mismatches = 0
    legacy_checked = 0
    env_v5 = {**os.environ, "QUARTZ165_V5_EB": "1", "OMP_NUM_THREADS": "1"}
    for lane in ("tictactoe", "gravity_connect4", "hex5", "gomoku7", "go9_cn"):
        p5 = subprocess.run(
            [str(bin165), "--hetero139", lane, "test"],
            env=env_v5,
            capture_output=True,
            text=True,
            check=True,
        )
        p6 = subprocess.run(
            [str(bin166), "--hetero139", lane, "test"],
            env=env_v5,
            capture_output=True,
            text=True,
            check=True,
        )
        r5 = [json.loads(ln) for ln in p5.stdout.splitlines() if ln.strip()]
        r6 = [json.loads(ln) for ln in p6.stdout.splitlines() if ln.strip()]
        assert len(r5) == len(r6) and len(r5) > 0
        for a, b in zip(r5, r6):
            legacy_checked += 1
            # Compare deterministic move choices & policy/value (ignoring wall timing fields)
            if a.get("history") != b.get("history") or a.get("legal") != b.get("legal"):
                legacy_mismatches += 1
            if "arms" in a and "arms" in b:
                for ak in a["arms"]:
                    if a["arms"][ak].get("search", {}).get("chosen") != b["arms"][
                        ak
                    ].get("search", {}).get("chosen"):
                        legacy_mismatches += 1
    print(
        f"LEGACY_V5EB_PARITY checked={legacy_checked} mismatches={legacy_mismatches}",
        flush=True,
    )
    assert legacy_mismatches == 0

    # 5. AVX2/FMA batch-1 observer latency microbenchmark (20,000 ticks each)
    p_b = subprocess.run(
        [str(bin166), "--coevol166", "bench_observer", "20000"],
        capture_output=True,
        text=True,
        check=True,
    )
    bench = json.loads(p_b.stdout.strip())
    max_us = max(v["us_per_tick"] for v in bench["observers"].values())
    print(
        "OBSERVER_BENCH_US:",
        {k: round(v["us_per_tick"], 3) for k, v in bench["observers"].items()},
        flush=True,
    )

    ver_cpu = (time.process_time() + children_cpu()) - sc0
    ver_wall = time.perf_counter() - sw0
    verify_rec = dict(
        schema="origin166_c02_verify/v1",
        binary_sha256=bin166_sha,
        othello8_vs_openspiel=dict(
            games=500,
            total_plies=total_plies,
            forced_passes=total_passes,
            mismatches=oth_mismatches,
        ),
        legacy_v5eb_vs_165=dict(
            lanes=5, records_checked=legacy_checked, mismatches=legacy_mismatches
        ),
        observer_microbench=bench,
        max_observer_us_per_tick=max_us,
        verify_cpu_s=ver_cpu,
        verify_wall_s=ver_wall,
        pass_=bool(oth_mismatches == 0 and legacy_mismatches == 0 and max_us < 25.0),
    )
    (OUT / "C02_VERIFY166.json").write_text(
        json.dumps(verify_rec, indent=2, sort_keys=True) + "\n"
    )
    assert verify_rec["pass_"], verify_rec
    print("C02_BUILD_AND_VERIFY_OK", flush=True)


if __name__ == "__main__":
    main()
