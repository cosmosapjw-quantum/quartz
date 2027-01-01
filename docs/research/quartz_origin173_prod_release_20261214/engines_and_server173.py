"""C05: Verify G_PROD_05 (1,200-query live mcts_demo --server lifecycle/RSS/TT-pool cap under QUARTZ173_PROD=1,
QUARTZ163_TT_REUSE=0 rollback == 0 B, legacy Origin165 V5_eb 5-lane 60-record parity == 0 mismatches,
quartz_prod vs baseline modes, malformed & Renju-fair rejection == 0 panics)
and G_PROD_07 (500+500 OpenSpiel Othello6/8, 8 external game engines 152 probes, and 14/14 adversarial audit pytest)."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common173 import BIN, D, DOC168, ROOT, RUN, RUN167, digest
from engines170 import hash_engine_assets


def read_rss_mib(pid: int) -> float:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            kb = int(line.split()[1])
            return kb / 1024.0
    return 0.0


def parse_tt_profile_stderr(stderr_text: str) -> dict:
    for line in reversed(stderr_text.splitlines()):
        line = line.strip()
        if '"quartz164_tt_profile"' in line:
            return json.loads(line)["quartz164_tt_profile"]
    return {
        "cap_bytes": 0,
        "live_bytes": 0,
        "hits": 0,
        "puts": 0,
        "drops": 0,
        "cap_evicts": 0,
        "missing_dump": True,
    }


def run_server_g_prod_05():
    """Run live mcts_demo --server stress, rollback, and legacy V5_eb parity checks."""
    # 1. 1,200 interleaved multi-game queries under QUARTZ173_PROD=1 QUARTZ164_TT_PROFILE=1
    env_prod = dict(
        os.environ, QUARTZ173_PROD="1", QUARTZ164_TT_PROFILE="1", OMP_NUM_THREADS="1"
    )
    proc = subprocess.Popen(
        [str(BIN), "--server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_prod,
        bufsize=1,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    queries = [
        {
            "cmd": "move",
            "game": "tictactoe",
            "board": [0] * 9,
            "player": 1,
            "iters": 16,
        },
        {
            "cmd": "move",
            "game": "chess",
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "iters": 12,
        },
        {
            "cmd": "move",
            "game": "gomoku15_free",
            "board": [0] * 225,
            "player": 1,
            "iters": 12,
        },
        {
            "cmd": "move",
            "game": "gomoku15_renju",
            "board": [0] * 225,
            "player": 1,
            "iters": 12,
        },
        {"cmd": "move", "game": "go9_cn", "board": [0] * 81, "player": 1, "iters": 12},
    ]
    rss_samples = {}
    ok_prod_mode = 0
    ok_base_mode = 0
    t0 = time.perf_counter()
    for i in range(1200):
        q = dict(queries[i % len(queries)])
        cm = "quartz_prod" if (i % 2 == 0) else "baseline"
        q["controller_mode"] = cm
        proc.stdin.write(json.dumps(q) + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        assert resp_line, f"Server EOF at query {i}"
        resp = json.loads(resp_line)
        assert "move" in resp and "error" not in resp, (i, q["game"], resp)
        if cm == "quartz_prod":
            ok_prod_mode += 1
        else:
            ok_base_mode += 1
        if i + 1 in (100, 200, 600, 1200):
            rss_samples[str(i + 1)] = read_rss_mib(proc.pid)

    # Malformed JSON & Renju fair_opening rejection on the SAME live server (0 panics!)
    panics = 0
    proc.stdin.write("{malformed json line\n")
    proc.stdin.flush()
    bad_resp = proc.stdout.readline()
    if proc.poll() is not None or not bad_resp:
        panics += 1

    proc.stdin.write(
        json.dumps(
            {
                "cmd": "selfplay",
                "game": "gomoku15_renju",
                "fair_opening": True,
                "iters": 4,
                "n_games": 1,
            }
        )
        + "\n"
    )
    proc.stdin.flush()
    renju_resp = json.loads(proc.stdout.readline())
    assert "error" in renju_resp and "renju" in renju_resp["error"].lower(), renju_resp
    if proc.poll() is not None:
        panics += 1

    # AUD2-01: Live standard spaced Python json.dumps non-empty board parsing & forced tactical moves
    spaced_ttt_q = {
        "cmd": "move",
        "game": "tictactoe",
        "board": [1, 1, 0, -1, -1, 0, 0, 0, 0],
        "player": 1,
        "controller_mode": "quartz_prod",
        "iters": 4,
    }
    proc.stdin.write(json.dumps(spaced_ttt_q) + "\n")
    proc.stdin.flush()
    spaced_ttt_resp = json.loads(proc.stdout.readline())
    assert spaced_ttt_resp.get("move") == 2, (
        f"AUD2-01 spaced JSON ttt failed: {spaced_ttt_resp}"
    )

    g15_blk = [0] * 225
    g15_blk[7 * 15 + 4] = 1
    g15_blk[0] = 1
    g15_blk[2] = 1
    g15_blk[4] = 1
    for c in range(5, 9):
        g15_blk[7 * 15 + c] = -1
    spaced_g15_q = {
        "cmd": "move",
        "game": "gomoku15_free",
        "board": g15_blk,
        "player": 1,
        "controller_mode": "quartz_prod",
        "iters": 8,
    }
    proc.stdin.write(json.dumps(spaced_g15_q) + "\n")
    proc.stdin.flush()
    spaced_g15_resp = json.loads(proc.stdout.readline())
    assert spaced_g15_resp.get("move") == 114, (
        f"AUD2-01 spaced JSON gomoku15 block failed: {spaced_g15_resp}"
    )

    # Query live TT pool telemetry BEFORE process exit (non-vacuous live_bytes & peak_bytes!)
    proc.stdin.write(json.dumps({"cmd": "tt_stats"}) + "\n")
    proc.stdin.flush()
    tt_live_resp = json.loads(proc.stdout.readline())

    # Clean EOF shutdown to trigger atexit(tt_profile_dump164)
    proc.stdin.close()
    stderr_prod = proc.stderr.read()
    rc_prod = proc.wait(timeout=30)
    assert rc_prod == 0, (rc_prod, stderr_prod[-500:])
    tt_prod = parse_tt_profile_stderr(stderr_prod)
    stress_s = time.perf_counter() - t0
    rss_drift = max(0.0, rss_samples["1200"] - rss_samples["200"])
    peak_bytes = max(
        int(tt_live_resp.get("peak_bytes", 0)),
        int(tt_live_resp.get("live_bytes", 0)),
        int(tt_prod.get("peak_bytes", 0)),
    )
    assert (
        peak_bytes > 0
        and int(tt_live_resp.get("hits", 0)) > 0
        and int(tt_live_resp.get("puts", 0)) > 0
    ), (tt_live_resp, tt_prod)
    tt_peak_mib = float(peak_bytes) / (1024.0 * 1024.0)
    print(
        f"[G_PROD_05 stress] 1200 queries ({stress_s:.1f}s) RSS200={rss_samples['200']:.2f}MiB "
        f"RSS1200={rss_samples['1200']:.2f}MiB drift={rss_drift:.2f}MiB TT_peak={tt_peak_mib:.3f}MiB "
        f"TT_live={tt_live_resp['live_bytes'] / 1048576.0:.3f}MiB hits={tt_live_resp['hits']} puts={tt_live_resp['puts']} panics={panics}",
        flush=True,
    )

    # 2. Rollback check: QUARTZ173_PROD=1 + QUARTZ163_TT_REUSE=0 + QUARTZ164_TT_PROFILE=1 -> 0 B pool!
    env_rb = dict(
        os.environ,
        QUARTZ173_PROD="1",
        QUARTZ163_TT_REUSE="0",
        QUARTZ164_TT_PROFILE="1",
        OMP_NUM_THREADS="1",
    )
    rb_input = (
        "\n".join(json.dumps(queries[i % len(queries)]) for i in range(60))
        + "\n"
        + json.dumps({"cmd": "tt_stats"})
        + "\n"
    )
    p_rb = subprocess.run(
        [str(BIN), "--server"],
        input=rb_input,
        text=True,
        capture_output=True,
        env=env_rb,
        timeout=60,
        check=True,
    )
    rb_lines = [json.loads(l) for l in p_rb.stdout.splitlines() if l.strip()]
    assert len(rb_lines) == 61 and all("move" in r for r in rb_lines[:60])
    tt_rb_live = rb_lines[60]
    tt_rb = parse_tt_profile_stderr(p_rb.stderr)
    rb_peak_bytes = max(
        int(tt_rb_live.get("peak_bytes", 0)),
        int(tt_rb_live.get("live_bytes", 0)),
        int(tt_rb.get("peak_bytes", 0)),
    )
    assert (
        rb_peak_bytes == 0
        and int(tt_rb_live["hits"]) == 0
        and int(tt_rb_live["puts"]) == 0
    ), (tt_rb_live, tt_rb)
    print(
        f"[G_PROD_05 rollback] QUARTZ163_TT_REUSE=0 peak_bytes={rb_peak_bytes} hits={tt_rb_live['hits']} puts={tt_rb_live['puts']}",
        flush=True,
    )

    # 2b. Live 4 MiB forced TT-cap eviction check (AUD-08 / Origin165 R08 G5d parity):
    #     Verifies cap_evicts > 0 and live/peak bytes stay strictly <= 4 MiB under QUARTZ164_TT_POOL_CAP_MIB=4.
    env_cap4 = dict(
        os.environ,
        QUARTZ173_PROD="1",
        QUARTZ164_TT_POOL_CAP_MIB="4",
        QUARTZ164_TT_PROFILE="1",
        OMP_NUM_THREADS="1",
    )
    cap4_queries = [
        {
            "cmd": "move",
            "game": "chess",
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "iters": 32,
            "controller_mode": "quartz_prod",
        },
        {
            "cmd": "move",
            "game": "gomoku15_free",
            "board": [0] * 225,
            "player": 1,
            "iters": 32,
            "controller_mode": "quartz_prod",
        },
        {
            "cmd": "move",
            "game": "go9_cn",
            "board": [0] * 81,
            "player": 1,
            "iters": 32,
            "controller_mode": "quartz_prod",
        },
    ]
    cap4_input = (
        "\n".join(json.dumps(cap4_queries[i % len(cap4_queries)]) for i in range(90))
        + "\n"
        + json.dumps({"cmd": "tt_stats"})
        + "\n"
    )
    p_cap4 = subprocess.run(
        [str(BIN), "--server"],
        input=cap4_input,
        text=True,
        capture_output=True,
        env=env_cap4,
        timeout=90,
        check=True,
    )
    cap4_lines = [json.loads(l) for l in p_cap4.stdout.splitlines() if l.strip()]
    assert len(cap4_lines) == 91 and all("move" in r for r in cap4_lines[:90])
    tt_cap4_live = cap4_lines[90]
    cap4_peak_mib = (
        max(
            int(tt_cap4_live.get("peak_bytes", 0)),
            int(tt_cap4_live.get("live_bytes", 0)),
        )
        / 1048576.0
    )
    cap4_evicts = int(tt_cap4_live.get("cap_evicts", 0))
    assert cap4_evicts > 0 and cap4_peak_mib <= 4.0001, (tt_cap4_live, cap4_peak_mib)
    print(
        f"[G_PROD_05 cap4_evict] QUARTZ164_TT_POOL_CAP_MIB=4 peak={cap4_peak_mib:.3f}MiB cap_evicts={cap4_evicts}",
        flush=True,
    )

    # 3. Legacy Origin165 V5_eb non-interference across 5 reference lanes (60 records) vs pinned mcts_demo165 traces
    env_v5 = dict(os.environ, QUARTZ165_V5_EB="1", OMP_NUM_THREADS="1")
    legacy_lanes = {}
    legacy_mismatches = 0
    legacy_records = 0
    for lane in ("tictactoe", "gravity_connect4", "hex5", "gomoku7", "go9_cn"):
        ref_path = RUN167 / f"legacy-{lane}-mcts_demo165.jsonl"
        ref_rows = [
            json.loads(l) for l in ref_path.read_text().splitlines() if l.strip()
        ]
        p_cur = subprocess.run(
            [str(BIN), "--hetero139", lane, "test"],
            env=env_v5,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        cur_rows = [json.loads(l) for l in p_cur.stdout.splitlines() if l.strip()]
        assert len(ref_rows) == len(cur_rows) and len(ref_rows) == 12, (
            lane,
            len(ref_rows),
            len(cur_rows),
        )
        mism = 0
        for a, b in zip(ref_rows, cur_rows):
            legacy_records += 1
            for field in ("history", "legal", "player", "p", "q"):
                if a.get(field) != b.get(field):
                    mism += 1
            for arm_k in ("B", "J", "reference"):
                if arm_k in a and arm_k in b:
                    for sf in ("best", "counts", "visits", "stop"):
                        if a[arm_k].get(sf) != b[arm_k].get(sf):
                            mism += 1
        legacy_mismatches += mism
        legacy_lanes[lane] = {
            "records": len(ref_rows),
            "mismatches": mism,
            "ref_sha256": digest(ref_path),
        }
    assert legacy_records == 60 and legacy_mismatches == 0, legacy_lanes
    print(
        f"[G_PROD_05 legacy V5_eb] checked={legacy_records} mismatches={legacy_mismatches}",
        flush=True,
    )

    return {
        "server_1200_query_tt_pool_peak_mib_max": tt_peak_mib,
        "server_steady_state_rss_drift_mib_max": rss_drift,
        "server_rss_samples_mib": rss_samples,
        "server_tt_stats_live_prod": tt_live_resp,
        "server_tt_profile_prod": tt_prod,
        "rollback_tt_reuse_0_peak_bytes": rb_peak_bytes,
        "rollback_tt_stats_live": tt_rb_live,
        "rollback_tt_profile": tt_rb,
        "cap_eviction_4mib_check": {
            "cap_mib": 4,
            "peak_mib": cap4_peak_mib,
            "cap_evicts": cap4_evicts,
            "tt_stats_live": tt_cap4_live,
            "passed": bool(cap4_evicts > 0 and cap4_peak_mib <= 4.0001),
        },
        "legacy_v5_eb_5lane_60rec_checked": legacy_records,
        "legacy_v5_eb_5lane_60rec_mismatches": legacy_mismatches,
        "legacy_v5_eb_lanes": legacy_lanes,
        "server_quartz_prod_and_baseline_modes_ok": (
            ok_prod_mode == 600 and ok_base_mode == 600
        ),
        "server_malformed_and_renju_fair_rejection_panics": panics,
        "stress_seconds": stress_s,
        "passed": bool(
            tt_peak_mib <= 32.0
            and rss_drift <= 16.0
            and rb_peak_bytes == 0
            and legacy_mismatches == 0
            and ok_prod_mode == 600
            and ok_base_mode == 600
            and panics == 0
        ),
    }


def run_oracles_g_prod_07():
    """Verify 500+500 OpenSpiel Othello6/8, 8 external engines (152 probes), and 14/14 adversarial audit pytest."""
    # 1. OpenSpiel Othello 6x6 and 8x8 (500 games each)
    othello_parity = {}
    with tempfile.TemporaryDirectory() as td:
        for size in (6, 8):
            oracle = RUN167 / f"oracle-build/oracle{size}"
            trace = Path(td) / f"othello{size}.jsonl"
            with trace.open("wb") as f:
                subprocess.run(
                    [str(BIN), "--coevol166", "othello_verify", "500", str(size)],
                    stdout=f,
                    check=True,
                )
            with trace.open("rb") as f:
                out = json.loads(
                    subprocess.check_output(
                        [str(oracle), str(size)], stdin=f, text=True
                    )
                )
            assert (
                out["size"] == size and out["games"] == 500 and out["mismatches"] == 0
            ), out
            othello_parity[f"othello{size}"] = dict(out, oracle_sha256=digest(oracle))
            print(
                f"[G_PROD_07 othello{size}] games={out['games']} plies={out['plies']} mismatches={out['mismatches']}",
                flush=True,
            )

    # 2. 8 External engines (19 cells x 8 roots = 152 probes)
    assets, host_engines = hash_engine_assets()
    with tempfile.TemporaryDirectory(prefix="qz173_ext_") as td:
        ext_out = Path(td) / "ext173.json"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(DOC168 / "external168.py"),
                "--repo",
                str(ROOT),
                "--out",
                str(ext_out),
                "--roots",
                "8",
                "--binary",
                str(BIN),
            ],
            check=True,
            timeout=480,
        )
        ext_data = json.loads(ext_out.read_text())

    summary_cells = []
    tot_valid = tot_illegal = tot_resign = 0
    engines_seen = set()
    for cell in ext_data["cells"]:
        rows = cell["rows"]
        valid = sum(r.get("legal") is True for r in rows)
        resign = sum(
            r.get("resignation") is True
            or r.get("move") == "resign"
            or r.get("reason") == "resign"
            for r in rows
        )
        illegal = sum(
            r.get("legal") is False
            and r.get("resignation") is not True
            and r.get("move") != "resign"
            and r.get("reason") != "resign"
            for r in rows
        )
        assert valid + resign + illegal == len(rows), (
            cell["engine"],
            valid,
            resign,
            illegal,
            len(rows),
        )
        tot_valid += valid
        tot_resign += resign
        tot_illegal += illegal
        if cell.get("error") is None and len(rows) > 0:
            engines_seen.add(cell["engine"])
        summary_cells.append(
            {
                "engine": cell["engine"],
                "rule": cell.get("rule", cell.get("lane")),
                "roots": len(rows),
                "valid": valid,
                "resign": resign,
                "illegal": illegal,
                "error": cell.get("error"),
            }
        )
    assert tot_illegal == 0 and all(c["error"] is None for c in summary_cells)
    print(
        f"[G_PROD_07 external] engines={len(engines_seen)} probes={sum(c['roots'] for c in summary_cells)} illegal={tot_illegal}",
        flush=True,
    )

    # 3. Adversarial audit pytest suite (must be 14 passed, 0 skipped, 0 failed! Run with -v to assert exact Rapfi Renju 305-board test!)
    pytest_bin = ROOT / "venv/bin/pytest"
    test_file = ROOT / "tests/test_adversarial_audit_20261213.py"
    out = subprocess.check_output(
        [str(pytest_bin), str(test_file), "-v"], cwd=ROOT, text=True, timeout=240
    )
    summary_line = [l.strip() for l in out.splitlines() if l.strip()][-1]
    m_pass = re.search(r"(\d+)\s+passed", summary_line)
    m_skip = re.search(r"(\d+)\s+skipped", summary_line)
    m_fail = re.search(r"(\d+)\s+failed", summary_line)
    n_pass = int(m_pass.group(1)) if m_pass else 0
    n_skip = int(m_skip.group(1)) if m_skip else 0
    n_fail = int(m_fail.group(1)) if m_fail else 0
    assert n_pass == 14 and n_skip == 0 and n_fail == 0, summary_line
    renju_test_passed = "test_rapfi_yxshowforbid_dense_board_parity PASSED" in out
    assert renju_test_passed, (
        "Expected test_rapfi_yxshowforbid_dense_board_parity PASSED in -v output"
    )
    print(
        f"[G_PROD_07 audit pytest] {summary_line} (renju_305_parity_test=PASSED)",
        flush=True,
    )

    renju_305_mismatches = 0 if renju_test_passed else 1

    return {
        "openspiel_othello6_500_games_mismatches": int(
            othello_parity["othello6"]["mismatches"]
        ),
        "openspiel_othello8_500_games_mismatches": int(
            othello_parity["othello8"]["mismatches"]
        ),
        "othello_detail": othello_parity,
        "external_8_engines_illegal_moves": tot_illegal,
        "external_8_engines_available_count": len(engines_seen),
        "external_engines_list": sorted(engines_seen),
        "external_total_probes": sum(c["roots"] for c in summary_cells),
        "external_cells": summary_cells,
        "assets": assets,
        "host_engines": host_engines,
        "rapfi_renju_305_boards_mismatches": renju_305_mismatches,
        "adversarial_audit_pytest_passed": n_pass,
        "adversarial_audit_pytest_skipped": n_skip,
        "adversarial_audit_pytest_failed": n_fail,
        "adversarial_audit_summary": summary_line,
        "passed": bool(
            othello_parity["othello6"]["mismatches"] == 0
            and othello_parity["othello8"]["mismatches"] == 0
            and tot_illegal == 0
            and len(engines_seen) == 8
            and renju_305_mismatches == 0
            and n_pass == 14
            and n_skip == 0
            and n_fail == 0
        ),
    }


def main():
    g05 = run_server_g_prod_05()
    g07 = run_oracles_g_prod_07()
    report = {
        "schema": "origin173_g_prod_05_07/v1",
        "binary_sha256": digest(BIN),
        "G_PROD_05": g05,
        "G_PROD_07": g07,
    }
    (D / "g_prod_05_07.json").write_text(json.dumps(report, indent=2) + "\n")
    assert g05["passed"], g05
    assert g07["passed"], g07
    print(
        f"C05 DONE: G_PROD_05=PASS (1200q RSS_drift={g05['server_steady_state_rss_drift_mib_max']:.2f}MiB, "
        f"TT_live={g05['server_1200_query_tt_pool_peak_mib_max']:.3f}MiB, rb0={g05['rollback_tt_reuse_0_peak_bytes']}B, legacy=0/60) | "
        f"G_PROD_07=PASS (Othello6/8=0/0, 8 engines {g07['external_total_probes']} probes 0 illegal, audit 14/14 0 skipped)"
    )


if __name__ == "__main__":
    main()
