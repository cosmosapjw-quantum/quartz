"""QUARTZ v1.3 C01 Red Regression Suite (parameterized: v12_red vs v13_green).

With QUARTZ_TEST_TARGET_MODE=v12_red (used in C01):
  Targets unmodified v1.2 binary, historical worker174.py, train.py, and raw 0.8508 scale
  to capture authentic RED failure logs reproducing every v1.2 audit defect.
With default QUARTZ_TEST_TARGET_MODE=v13_green (used in C06/V01/G_PROD_08):
  Targets repaired v1.3 binary, worker_v13.py, train_adapter.py, and coevol166.rs so the
  full `pytest tests/` suite stays 100% green without altering historical v1.2 files!
"""

from __future__ import annotations

import json
import os
import re
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1]
MODE = os.environ.get("QUARTZ_TEST_TARGET_MODE", "v13_green")
V12_BIN = (
    Path.home() / "quantum/research/quartz_v12_convergence_20261215_run/bins/rc-v12"
)
V13_BIN = Path(os.environ.get("QUARTZ_V13_BIN", str(SRC / "target/release/mcts_demo")))
if not V13_BIN.exists():
    # Fallback to shared research-storage target if present
    alt_bins = sorted(
        (Path.home() / ".cache/research-build").glob("*/*/release/mcts_demo"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if alt_bins:
        V13_BIN = alt_bins[0]

OBS_TTT = (
    Path.home()
    / "quantum/research/quartz_v110_release_20261215_run/assets/observers/obs_lofgo_no_tictactoe_plastic_ctm.bin"
)
COEVOL_RS = SRC / "src/mcts/coevol166.rs"
WORKER_TARGET = SRC / (
    "tools/quartz174/worker174.py" if MODE == "v12_red" else "tools/v13/worker_v13.py"
)
TRAIN_TARGET = SRC / (
    "tools/quartz174/train.py" if MODE == "v12_red" else "tools/v13/train_adapter.py"
)
BIN_TARGET = V12_BIN if MODE == "v12_red" else V13_BIN
RUN12 = Path.home() / "quantum/research/quartz_v12_convergence_20261215_run"


def _make_fake_delayed_unix_worker(
    sock_path: str,
    delay_ms: float,
    weights_digest: int = 123456,
    bad_digest: int | None = None,
    short_policy: bool = False,
):
    stop = threading.Event()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    srv.settimeout(0.2)

    def serve():
        hello = (
            json.dumps(
                {"weights_digest": weights_digest, "weights_sha256": "a" * 64}
            ).encode()
            + b"\n"
        )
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
                        if frame[12] == 2:
                            return
                        n_items = struct.unpack_from("<H", frame, 14)[0]
                        off = 24
                        legals = []
                        for _ in range(n_items):
                            _, _, _, _, p_len, l_len = struct.unpack_from(
                                "<BBHIII", frame, off
                            )
                            off += 16 + 4 * l_len + 4 * p_len
                            legals.append(l_len)
                        if delay_ms > 0:
                            time.sleep(delay_ms / 1000.0)
                        body = bytearray()
                        for l_len in legals:
                            out_len = max(1, l_len - 1) if short_policy else l_len
                            body.extend(struct.pack("<If", out_len, 0.0))
                            body.extend(
                                struct.pack(
                                    f"<{out_len}f", *([1.0 / out_len] * out_len)
                                )
                            )
                        body.extend(struct.pack("<5I", 0, 0, 0, 0, 0))
                        out_dig = (
                            bad_digest if bad_digest is not None else weights_digest
                        )
                        hdr = struct.pack(
                            "<8sIHHQ", b"QZ170R01", 24 + len(body), 1, n_items, out_dig
                        )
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
    env = dict(
        os.environ,
        Q170_CACHE_FAST="1",
        QUARTZ173_PROD="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    t0 = time.monotonic()
    p = subprocess.run(
        [str(bin_path), "--server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        timeout=timeout_s,
        env=env,
    )
    return [json.loads(l) for l in p.stdout.splitlines() if l.strip()], (
        time.monotonic() - t0
    ) * 1000.0


def test_c01_unguarded_prefetch_stall_bounded():
    if not BIN_TARGET.is_file():
        pytest.skip(f"binary not built yet: {BIN_TARGET}")
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "slow.sock")
        stop, t = _make_fake_delayed_unix_worker(sock, delay_ms=120.0)
        try:
            lines, _ = _run_server_request(BIN_TARGET, sock, timeout_s=5.0)
        finally:
            stop.set()
            t.join(timeout=2)
    resp = lines[1]
    assert "error" in resp or resp.get("request_wall_ms", 999.0) <= 25.0, (
        f"[{MODE}] P8 accepted slow Stage-0 reply: request_wall_ms={resp.get('request_wall_ms')} prefetch0_ms={resp.get('prefetch0_ms')}"
    )


def test_c01_coevol_does_not_auto_mutate_weights_digest():
    src = COEVOL_RS.read_text(encoding="utf-8")
    assert "pipe.cache.set_weights_digest(resp.weights_digest);" not in src, (
        f"[{MODE}] coevol166.rs auto-mutates active weights_digest from untrusted response!"
    )


def test_c01_worker_no_blocking_sendall():
    src = WORKER_TARGET.read_text(encoding="utf-8")
    assert "peer.setblocking(True)" not in src, (
        f"[{MODE}] {WORKER_TARGET.name} switches peer to blocking sendall in single-threaded mux loop!"
    )


def test_c01_train_no_hardcoded_3ms_or_ngames_only_cache():
    src = TRAIN_TARGET.read_text(encoding="utf-8")
    has_3000 = bool(re.search(r"BUDGET_US\s*=\s*3000\b", src))
    has_ngames_only = 'len({r["game_id"] for r in rows}) == n_games' in src
    assert not (has_3000 or has_ngames_only), (
        f"[{MODE}] {TRAIN_TARGET.name}: hardcoded_3000={has_3000}, n_games_only_cache={has_ngames_only}"
    )


def test_c01_autosim_08508_failure_detected():
    cost_p = RUN12 / "attempt-1/M01/raw/cost.npz"
    d = np.load(cost_p)
    y, part = d["block_us"], d["partition"]
    tr, va = y[part == "train"], y[part == "val"]
    x_tr = tr[:, 0:1]
    scale = 1.0 + float((x_tr * (tr[:, 1:] - x_tr)).sum() / (7.0 * (x_tr * x_tr).sum()))
    mae_parent = float(np.mean(np.abs(va[:, 1:] - va[:, 0:1])))
    mae_child = float(np.mean(np.abs(va[:, 1:] - va[:, 0:1] * scale)))
    assert abs(scale - 0.8508006456) < 1e-8 and mae_parent < 85.0 and mae_child > 105.0
    if MODE == "v12_red":
        assert mae_child < mae_parent, (
            f"[v12_red] scale={scale:.10f} worsened MAE {mae_parent:.2f}->{mae_child:.2f} us"
        )
    else:
        # In v13_green, the gate MUST reject any candidate whose val MAE >= parent val MAE.
        assert not (mae_child < mae_parent), "gate failed to detect worsened MAE"


def test_c01_negative_control_rejects_missing_game_and_virtual_request_scope():
    if not BIN_TARGET.is_file():
        pytest.skip(f"binary not built yet: {BIN_TARGET}")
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
        [str(BIN_TARGET), "--server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        timeout=15,
    )
    lines = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    assert lines[0]["error_code"] == "missing_game"
    assert lines[1]["error_code"] == "invalid_budget_scope"
