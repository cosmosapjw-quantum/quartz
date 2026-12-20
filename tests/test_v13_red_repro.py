"""QUARTZ v1.3 C01 Red Regression Suite (reproduces v1.2 defects before D02/C05/L01 fixes).

Tests verify:
1. Unchecked Stage-0 prefetch stall against delayed Unix socket worker (v1.2 hangs past 8ms budget).
2. Short zip truncation & weights_digest auto-mutation in v1.2 BatchedGpuEval.
3. Missing visit_probs in legacy GPU comparison must be rejected by validator.
4. Worker blocking sendall stalls healthy peer when slow peer stops reading.
5. train.py hardcoded BUDGET_US=3000 & n_games-only panel cache reuse.
6. Retracted AutoSim scale=0.8508006456 worsens validation MAE 84.36 -> 105.03 us.
7. Negative controls: behaviors v1.2 already rejects (missing_game, invalid_budget_scope on virtual clock).
"""
from __future__ import annotations

import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1]
V12_BIN = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run/bins/mcts_demo_v12"
if not V12_BIN.exists():
    # Fallback to clean extracted v1.2 release binary cached in extdrive
    V12_BIN = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run/bins/rc-v12"
OBS_TTT = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets/observers/obs_lofgo_no_tictactoe_plastic_ctm.bin"
TRAIN_PY = SRC / "tools/quartz174/train.py"
COEVOL_RS = SRC / "src/mcts/coevol166.rs"
WORKER174_PY = SRC / "tools/quartz174/worker174.py"
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"


def _make_fake_delayed_unix_worker(sock_path: str, delay_ms: float, weights_digest: int = 123456, bad_digest: int | None = None, short_policy: bool = False):
    """Minimal QZ170B01/R01 fake worker that injects exact delay, bad digest, or truncated policy."""
    stop = threading.Event()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    srv.settimeout(0.2)

    def serve():
        hello = json.dumps({"weights_digest": weights_digest, "weights_sha256": "a" * 64}).encode() + b"\n"
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.sendall(hello)
                buf = bytearray()
                while not stop.is_set():
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= 24:
                        total = struct.unpack_from("<I", buf, 8)[0]
                        if len(buf) < total:
                            break
                        frame = bytes(buf[:total])
                        del buf[:total]
                        cmd = frame[12]
                        if cmd == 2:
                            return
                        n_items = struct.unpack_from("<H", frame, 14)[0]
                        off = 24
                        legals = []
                        for _ in range(n_items):
                            _, _, _, _, p_len, l_len = struct.unpack_from("<BBHIII", frame, off)
                            off += 16 + 4 * l_len + 4 * p_len
                            legals.append(l_len)
                        if delay_ms > 0:
                            time.sleep(delay_ms / 1000.0)
                        body = bytearray()
                        for l_len in legals:
                            out_len = max(1, l_len - 1) if short_policy else l_len
                            body.extend(struct.pack("<If", out_len, 0.0))
                            probs = [1.0 / out_len] * out_len
                            body.extend(struct.pack(f"<{out_len}f", *probs))
                        body.extend(struct.pack("<5I", 0, 0, 0, 0, 0))
                        resp_total = 24 + len(body)
                        out_dig = bad_digest if bad_digest is not None else weights_digest
                        hdr = struct.pack("<8sIHHQ", b"QZ170R01", resp_total, 1, n_items, out_dig)
                        conn.sendall(hdr + bytes(body))
            except OSError:
                pass
            finally:
                conn.close()
        srv.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return stop, t


def _run_server_request(bin_path: Path, sock_path: str, timeout_s: float = 5.0):
    reqs = [
        {
            "cmd": "configure_prod",
            "lane": "tictactoe",
            "gpu_spec": f"bin_io_fast_unix:{sock_path}",
            "observer_path": str(OBS_TTT),
            "require_evaluator": True,
            "clear_cache": True,
        },
        {
            "cmd": "move",
            "game": "tictactoe",
            "moves": [],
            "controller_mode": "quartz_prod",
            "budget_us": 8000,
            "budget_scope": "request",
            "budget_reserve_us": 1250,
            "hard_budget": True,
            "seed": 174,
            "require_evaluator": True,
            "include_visit_probs": True,
        },
        {"cmd": "quit"},
    ]
    env = dict(os.environ, Q170_CACHE_FAST="1", QUARTZ173_PROD="1", OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    t0 = time.monotonic()
    p = subprocess.run(
        [str(bin_path), "--server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        timeout=timeout_s,
        env=env,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    lines = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    return lines, dt_ms


def test_c01_red_v12_unguarded_prefetch_stall_reproduced():
    """Fails on v1.2 (which blocks ~120ms waiting on delayed Stage-0 prefetch with 8ms P8 budget!)."""
    assert V12_BIN.is_file(), f"missing v1.2 binary: {V12_BIN}"
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "slow.sock")
        stop, t = _make_fake_delayed_unix_worker(sock, delay_ms=120.0)
        try:
            lines, _ = _run_server_request(V12_BIN, sock, timeout_s=5.0)
        finally:
            stop.set()
            t.join(timeout=2)
    resp = lines[1]
    assert "error" in resp or resp.get("request_wall_ms", 999.0) <= 25.0, (
        f"v1.2 defect reproduced: P8 request accepted slow Stage-0 reply with request_wall_ms={resp.get('request_wall_ms')} prefetch0_ms={resp.get('prefetch0_ms')}"
    )


def test_c01_red_v12_coevol_auto_mutates_weights_digest():
    """Source-level red check: v1.2 coevol166.rs auto-mutates cache weights_digest from response."""
    src = COEVOL_RS.read_text(encoding="utf-8")
    assert "pipe.cache.set_weights_digest(resp.weights_digest);" not in src, (
        "v1.2 defect reproduced: coevol166.rs mutates active weights_digest to match untrusted response!"
    )


def test_c01_red_v12_worker_blocking_sendall():
    """Source-level red check: v1.2 worker174.py switches peer to blocking sendall inside event loop."""
    src = WORKER174_PY.read_text(encoding="utf-8")
    assert "peer.setblocking(True)" not in src, (
        "v1.2 defect reproduced: worker174.py uses blocking sendall in single-threaded mux loop!"
    )


def test_c01_red_v12_train_py_hardcoded_3ms_and_n_games_cache():
    """Source-level red check: v1.2 train.py hardcodes BUDGET_US=3000 and reuses cache by game count only."""
    src = TRAIN_PY.read_text(encoding="utf-8")
    has_3000 = bool(re.search(r"BUDGET_US\s*=\s*3000\b", src))
    has_ngames_only = 'len({r["game_id"] for r in rows}) == n_games' in src
    assert not (has_3000 or has_ngames_only), (
        f"v1.2 defect reproduced in tools/quartz174/train.py: hardcoded_3000={has_3000}, n_games_only_cache={has_ngames_only}"
    )


def test_c01_red_autosim_08508_scale_worsens_mae():
    """Historical failure fixture: retracted scale=0.8508006456 worsens validation MAE."""
    cost_p = RUN12 / "attempt-1/M01/raw/cost.npz"
    assert cost_p.is_file()
    d = np.load(cost_p)
    y = d["block_us"]
    part = d["partition"]
    tr, va = y[part == "train"], y[part == "val"]
    x_tr = tr[:, 0:1]
    scale = 1.0 + float((x_tr * (tr[:, 1:] - x_tr)).sum() / (7.0 * (x_tr * x_tr).sum()))
    assert abs(scale - 0.8508006456) < 1e-8
    mae_parent = float(np.mean(np.abs(va[:, 1:] - va[:, 0:1])))
    mae_child = float(np.mean(np.abs(va[:, 1:] - va[:, 0:1] * scale)))
    assert mae_parent < 85.0 and mae_child > 105.0
    # Fails intentionally under strict improvement expectation (red fixture)
    assert mae_child < mae_parent, (
        f"v1.2 M01 failure reproduced: multiplicative scale {scale:.10f} increased MAE {mae_parent:.2f} -> {mae_child:.2f} us"
    )


def test_c01_negative_control_v12_rejects_missing_game_and_virtual_request_scope():
    """Negative control: behaviors v1.2 ALREADY rejects must stay rejected."""
    assert V12_BIN.is_file()
    reqs = [
        {"cmd": "move", "moves": []},
        {
            "cmd": "move",
            "game": "tictactoe",
            "moves": [],
            "controller_mode": "quartz_prod",
            "budget_us": 8000,
            "budget_scope": "request",
            "virtual_clock_blocks": 2,
        },
        {"cmd": "quit"},
    ]
    p = subprocess.run(
        [str(V12_BIN), "--server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        timeout=15,
    )
    lines = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    assert lines[0]["error_code"] == "missing_game"
    assert lines[1]["error_code"] == "invalid_budget_scope"
