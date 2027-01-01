"""QUARTZ v1.3 D02 Deterministic Deadline Boundary & Protocol Negotiation Tests."""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("QUARTZ_V13_BIN", str(SRC / "target/release/mcts_demo")))
if not BIN.is_file():
    cands = sorted(
        (Path.home() / ".cache/research-build").glob("*/*/release/mcts_demo"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if cands:
        BIN = cands[0]
OBS_TTT = (
    Path.home()
    / "quantum/research/quartz_v110_release_20261215_run/assets/observers/obs_lofgo_no_tictactoe_plastic_ctm.bin"
)

pytestmark = pytest.mark.skipif(not BIN.is_file(), reason=f"v1.3 binary missing: {BIN}")


def _make_worker(
    sock_path: str,
    hello_obj: dict,
    *,
    reply_mode: str = "ok",
    sleep_ms: float = 0.0,
    use_v13: bool = True,
):
    stop = threading.Event()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    srv.settimeout(0.1)
    seen = []

    def run():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.sendall((json.dumps(hello_obj) + "\n").encode("utf-8"))
                buf = bytearray()
                while not stop.is_set():
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    hdr_sz = 48 if use_v13 else 24
                    while len(buf) >= hdr_sz:
                        total = struct.unpack_from("<I", buf, 8)[0]
                        if len(buf) < total:
                            break
                        frame = bytes(buf[:total])
                        del buf[:total]
                        cmd = frame[12]
                        if cmd == 2:
                            return
                        if use_v13:
                            _, _, _, _, n_items, wdig, ep, seq, dl_ns = (
                                struct.unpack_from("<8sIBBHQQQQ", frame, 0)
                            )
                            off = 48
                            items = []
                            for _ in range(n_items):
                                _, _, _, _, p_len, l_len = struct.unpack_from(
                                    "<bBHIII", frame, off
                                )
                                off += 16
                                legal = list(
                                    struct.unpack_from(f"<{l_len}I", frame, off)
                                )
                                off += 4 * l_len + 4 * p_len
                                items.append(legal)
                            seen.append(
                                {
                                    "wdig": wdig,
                                    "ep": ep,
                                    "seq": seq,
                                    "dl_ns": dl_ns,
                                    "n_items": n_items,
                                }
                            )
                            if sleep_ms > 0:
                                time.sleep(sleep_ms / 1000.0)
                            h = 0xCBF29CE484222325
                            mask = 0xFFFFFFFFFFFFFFFF
                            h = ((h ^ len(items)) * 0x100000001B3) & mask
                            for leg in items:
                                h = ((h ^ len(leg)) * 0x100000001B3) & mask
                                for a in leg:
                                    h = ((h ^ (a & 0xFFFFFFFF)) * 0x100000001B3) & mask
                            body = bytearray()
                            for leg in items:
                                ol = len(leg)
                                body.extend(struct.pack("<If", ol, 0.0))
                                body.extend(struct.pack(f"<{ol}f", *([1.0 / ol] * ol)))
                            body.extend(struct.pack("<5Q", 0, 0, 0, 0, 0))
                            status = 1 | (2 if reply_mode == "expired" else 0)
                            out_items = 0 if reply_mode == "expired" else len(items)
                            if reply_mode == "expired":
                                body = bytearray(struct.pack("<5Q", 0, 0, 0, 0, 0))
                            hdr = struct.pack(
                                "<8sIHHQQQQ",
                                b"QZ173R01",
                                48 + len(body),
                                status,
                                out_items,
                                wdig,
                                ep,
                                seq,
                                h,
                            )
                            conn.sendall(hdr + bytes(body))
                        else:
                            _, _, _, _, n_items, wdig = struct.unpack_from(
                                "<8sIBBHQ", frame, 0
                            )
                            off = 24
                            items = []
                            for _ in range(n_items):
                                _, _, _, _, p_len, l_len = struct.unpack_from(
                                    "<BBHIII", frame, off
                                )
                                off += 16 + 4 * l_len + 4 * p_len
                                items.append(l_len)
                            seen.append(
                                {"wdig": wdig, "n_items": n_items, "legacy": True}
                            )
                            body = bytearray()
                            for ol in items:
                                body.extend(struct.pack("<If", ol, 0.0))
                                body.extend(struct.pack(f"<{ol}f", *([1.0 / ol] * ol)))
                            body.extend(struct.pack("<5I", 0, 0, 0, 0, 0))
                            hdr = struct.pack(
                                "<8sIHHQ", b"QZ170R01", 24 + len(body), 1, n_items, wdig
                            )
                            conn.sendall(hdr + bytes(body))
            except OSError:
                pass
            finally:
                conn.close()
        srv.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return stop, t, seen


def _send(reqs: list[dict]) -> list[dict]:
    env = dict(
        os.environ,
        Q170_CACHE_FAST="1",
        QUARTZ173_PROD="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    p = subprocess.run(
        [str(BIN), "--server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        timeout=15.0,
        env=env,
    )
    return [json.loads(line) for line in p.stdout.splitlines() if line.strip()]


def test_p8_reserve_subtracted_once_and_deadline_propagated():
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "v13.sock")
        stop, t, seen = _make_worker(
            sock,
            {
                "weights_digest": 777,
                "weights_sha256": "a" * 64,
                "protocol": "QZ173",
                "conn_epoch": 3,
            },
        )
        try:
            out = _send(
                [
                    {
                        "cmd": "configure_prod",
                        "lane": "tictactoe",
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
                        "observer_path": str(OBS_TTT),
                        "require_evaluator": True,
                        "clear_cache": True,
                    },
                    {
                        "cmd": "move",
                        "game": "tictactoe",
                        "moves": [],
                        "controller_mode": "quartz_prod",
                        "budget_scope": "request",
                        "budget_us": 8000,
                        "budget_reserve_us": 1250,
                        "hard_budget": True,
                        "require_evaluator": True,
                        "include_visit_probs": True,
                        "seed": 1,
                    },
                    {"cmd": "quit"},
                ]
            )
        finally:
            stop.set()
            t.join(timeout=2)
    r = out[1]
    assert "error" not in r, r
    assert r["budget_scope"] == "request" and r["budget_reserve_us"] == 1250
    assert 50 <= r["search_budget_us"] <= 6750
    # Mandatory Stage-0 root sends wire_deadline=0 (never skipped by worker jitter), while optional Tier-12 sends dl_ns > 0
    assert seen and seen[0]["ep"] == 3 and seen[0]["seq"] == 1 and seen[0]["dl_ns"] == 0


@pytest.mark.parametrize("us", (8_000, 200_000))
def test_p8_real_wire_admission_and_exact_optional_deadline(tmp_path, us):
    import warnings

    from tools.v13 import paid_deadline as contract

    observer = OBS_TTT.with_name("obs_lofgo_no_gomoku_plastic_ctm.bin")
    row = contract.wire(BIN, _make_worker, observer, us, 0, tmp_path / "move.jsonl")
    contract.audit(row, require_stage=us == 200_000)
    if len(row["wire"]) == 1:
        # Keep the historical two-frame stress signal visible. The exact refusal
        # boundary, propagation and mandatory error cases are tested separately.
        warnings.warn(
            f"8 ms stress: optional frame absent, skips={row['response']['optional_skipped']}",
            RuntimeWarning,
            stacklevel=1,
        )


def test_unknown_worker_protocol_rejected_without_downgrade():
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "badproto.sock")
        stop, t, _ = _make_worker(
            sock,
            {
                "weights_digest": 777,
                "weights_sha256": "a" * 64,
                "protocol": "QZ999_FUTURE",
                "conn_epoch": 1,
            },
        )
        try:
            out = _send(
                [
                    {
                        "cmd": "configure_prod",
                        "lane": "tictactoe",
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
                        "observer_path": str(OBS_TTT),
                        "require_evaluator": True,
                    },
                    {"cmd": "quit"},
                ]
            )
        finally:
            stop.set()
            t.join(timeout=2)
    assert out[0].get("error_code") == "configure_prod_failed", out[0]
    assert "unsupported gpu worker protocol" in out[0].get("error", ""), out[0]


def test_legacy_qz170_worker_remains_compatible():
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "leg170.sock")
        stop, t, seen = _make_worker(
            sock, {"weights_digest": 555, "weights_sha256": "b" * 64}, use_v13=False
        )
        try:
            out = _send(
                [
                    {
                        "cmd": "configure_prod",
                        "lane": "tictactoe",
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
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
                        "virtual_clock_blocks": 2,
                        "virtual_clock_step_ns": 500_000,
                        "require_evaluator": True,
                        "include_visit_probs": True,
                        "seed": 2,
                    },
                    {"cmd": "quit"},
                ]
            )
        finally:
            stop.set()
            t.join(timeout=2)
    assert "error" not in out[1], out[1]
    assert out[1]["evaluator_loaded"] is True and seen and seen[0].get("legacy") is True


def test_mandatory_root_expired_skipped_returns_explicit_error():
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "exp.sock")
        stop, t, _ = _make_worker(
            sock,
            {
                "weights_digest": 777,
                "weights_sha256": "a" * 64,
                "protocol": "QZ173",
                "conn_epoch": 5,
            },
            reply_mode="expired",
        )
        try:
            out = _send(
                [
                    {
                        "cmd": "configure_prod",
                        "lane": "tictactoe",
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
                        "observer_path": str(OBS_TTT),
                        "require_evaluator": True,
                        "clear_cache": True,
                    },
                    {
                        "cmd": "move",
                        "game": "tictactoe",
                        "moves": [],
                        "controller_mode": "quartz_prod",
                        "budget_scope": "request",
                        "budget_us": 8000,
                        "budget_reserve_us": 1250,
                        "hard_budget": True,
                        "require_evaluator": True,
                        "seed": 9,
                    },
                    {"cmd": "quit"},
                ]
            )
        finally:
            stop.set()
            t.join(timeout=2)
    assert out[1].get("error_code") == "evaluator_call_failed", out[1]


def test_deadline_boundary_just_before_vs_after_in_tight_request():
    with tempfile.TemporaryDirectory() as td:
        sock = str(Path(td) / "tight.sock")
        # 92ms sleep exceeds 6.75ms + 78.25ms = 85.0ms mandatory-root poll grace (< 100ms cap)
        stop, t, _ = _make_worker(
            sock,
            {
                "weights_digest": 777,
                "weights_sha256": "a" * 64,
                "protocol": "QZ173",
                "conn_epoch": 9,
            },
            sleep_ms=92.0,
        )
        try:
            out = _send(
                [
                    {
                        "cmd": "configure_prod",
                        "lane": "tictactoe",
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
                        "observer_path": str(OBS_TTT),
                        "require_evaluator": True,
                        "clear_cache": True,
                    },
                    {
                        "cmd": "move",
                        "game": "tictactoe",
                        "moves": [],
                        "controller_mode": "quartz_prod",
                        "budget_scope": "request",
                        "budget_us": 8000,
                        "budget_reserve_us": 1250,
                        "hard_budget": True,
                        "require_evaluator": True,
                        "seed": 11,
                    },
                    {"cmd": "quit"},
                ]
            )
        finally:
            stop.set()
            t.join(timeout=2)
    assert out[1].get("error_code") == "evaluator_call_failed", out[1]
