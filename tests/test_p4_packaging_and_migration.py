"""P4 packaging, CLI migration helper, and go9_cn self-play ply cap checks."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from quartz import chess_stockfish as csf
from quartz.migration import check_checkpoint, verify_protocol


def test_check_checkpoint_valid_and_nonfinite_rejected(tmp_path: Path):
    good = tmp_path / "good.pt"
    torch.save({"cfg": {"mode": "matched_mean"}, "model_state_dict": {"w": torch.zeros(4, 4)}}, good)
    res = check_checkpoint(good)
    assert res["ok"] is True
    assert res["param_count"] == 16
    assert res["has_cfg"] is True
    assert res["all_finite"] is True

    bad = tmp_path / "bad.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([1.0, float("nan")])}}, bad)
    with pytest.raises(ValueError, match="non-finite"):
        check_checkpoint(bad)

    missing_sd = tmp_path / "empty.pt"
    torch.save({"cfg": {}}, missing_sd)
    with pytest.raises(ValueError, match="model_state_dict"):
        check_checkpoint(missing_sd)


def test_verify_protocol_detects_sf16_and_sf19(tmp_path: Path):
    d16 = tmp_path / "sf16"
    d16.mkdir()
    (d16 / "protocol.json").write_text(json.dumps({"sf": csf.STOCKFISH_16_LEGACY_SHA256}), encoding="utf-8")
    r16 = verify_protocol(d16)
    assert r16["status"] == "LEGACY_SF16_REQUIRES_MIGRATION"

    d19 = tmp_path / "sf19"
    d19.mkdir()
    (d19 / "protocol.json").write_text(
        json.dumps({"sf": csf.STOCKFISH_19_SHA256, "sf_version": "Stockfish-19", "effective_anchor_elo": 1249.92}),
        encoding="utf-8",
    )
    r19 = verify_protocol(d19)
    assert r19["status"] == "SF19_CURRENT"
    assert r19["effective_anchor_elo"] == 1249.92


def test_quartz_migrate_cli_help_and_pyproject_entrypoints():
    proc = subprocess.run(
        [sys.executable, "-m", "quartz.migration", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--check-checkpoint" in proc.stdout
    assert "--verify-protocol" in proc.stdout
    assert "--migrate-campaign" in proc.stdout

    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'quartz-uci = "quartz.uci:main"' in pyproject
    assert 'quartz-migrate = "quartz.migration:main"' in pyproject


def test_go9_selfplay_max_plies_allows_natural_double_pass():
    from tools.v13.l02_architectures import SELFPLAY_MAX_PLIES

    for lane in ("go9_cn", "go9_jp", "go9_kr"):
        if lane in SELFPLAY_MAX_PLIES:
            assert SELFPLAY_MAX_PLIES[lane] >= 360


def test_uci_cpu_fallback_standalone_without_tools(monkeypatch, tmp_path: Path):
    from contextlib import ExitStack
    from quartz import uci

    monkeypatch.setitem(sys.modules, "tools", None)
    monkeypatch.setitem(sys.modules, "tools.v13", None)
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert '"chess>=1.10,<2"' in pyproject
    # chess must live strictly in optional extra [uci], never core [project].dependencies
    import tomllib

    data = tomllib.loads(pyproject)
    assert all(not d.startswith("chess") for d in data["project"]["dependencies"])
    assert any(d.startswith("chess") for d in data["project"]["optional-dependencies"]["uci"])

    fake = tmp_path / "fake_server.py"
    fake.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('cmd') == 'quit': break\n"
        "    if req.get('cmd') == 'configure_prod':\n"
        "        print(json.dumps({'configured': True}), flush=True)\n"
        "        continue\n"
        "    assert 'moves' in req and 'fen' not in req, req\n"
        "    print(json.dumps({'move_str': 'e2e4', 'blocks': 1, 'sims_total': 8}), flush=True)\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "fake_mcts.sh"
    wrapper.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{fake}' \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)

    with ExitStack() as stack:
        backend = uci.CpuFallbackBackend(stack, wrapper)
        board = uci.parse_position(["startpos"])
        mv, info = backend.search(board, "virtual")
        assert mv == "e2e4"
        assert "CPU_FALLBACK" in info
        backend.reset()

    with ExitStack() as stack:
        with pytest.raises(RuntimeError, match="tools.v13"):
            uci.GpuNativeBackend(stack, wrapper, tmp_path / "none.pt", "0" * 64)


def test_uci_help_without_chess_and_shredder_fen_parse():
    from quartz import uci

    proc = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['chess']=None; from quartz import uci; uci.main(['--help'])"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--allow-cpu-fallback" in proc.stdout

    board = uci.parse_position(
        ["fen", "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR", "w", "HFhf", "-", "0", "1", "moves", "e1f3"],
        chess960=True,
    )
    assert board.root_fen == "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1"
    assert [m.uci() for m in board.move_stack] == ["e1f3"]


def test_local_json_server_disposes_on_timeout_and_recovers(tmp_path: Path):
    from quartz import uci

    marker = tmp_path / "count.txt"
    fake = tmp_path / "stall_once.py"
    fake.write_text(
        f"import json, pathlib, sys, time\n"
        f"mp = pathlib.Path({str(marker)!r})\n"
        f"n = int(mp.read_text()) if mp.exists() else 0\n"
        f"mp.write_text(str(n + 1))\n"
        f"for line in sys.stdin:\n"
        f"    req = json.loads(line)\n"
        f"    if req.get('cmd') == 'quit': break\n"
        f"    if n == 0:\n"
        f"        sys.stdout.write('{{\"stale\":')\n"
        f"        sys.stdout.flush()\n"
        f"        time.sleep(2.0)\n"
        f"    print(json.dumps({{'ok': True, 'run': n, 'id': req.get('id')}}), flush=True)\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "stall.sh"
    wrapper.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{fake}' \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    srv = uci._LocalJsonServer(wrapper)
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            srv.send({"id": 1}, timeout_ms=200.0)
        res = srv.send({"id": 2}, timeout_ms=2000.0)["response"]
        assert res == {"ok": True, "run": 1, "id": 2}
    finally:
        srv.close()


def test_uci_go_infinite_waits_for_stop_and_cuda_fallback_without_tools(monkeypatch, tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    import io
    import threading
    import time
    from quartz import uci

    class _FastEngine:
        identity = "mock"
        def reset(self): pass
        def search(self, board, clock, *, chess960=False):
            return "e2e4", "mock_ok"

    out = io.StringIO()
    with ThreadPoolExecutor(max_workers=1) as pool:
        sess = uci.UciSession(out, _FastEngine, pool)
        sess.handle("position", ["startpos"])
        sess.handle("go", ["infinite"])
        time.sleep(0.08)
        assert "bestmove" not in out.getvalue()
        sess.handle("stop", [])
        assert "bestmove e2e4" in out.getvalue()

    # Main factory falls back cleanly on CUDA host when tools.v13 is absent
    monkeypatch.setitem(sys.modules, "tools", None)
    monkeypatch.setitem(sys.modules, "tools.v13", None)
    monkeypatch.setitem(sys.modules, "tools.v13.a6_field", None)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fake_bin = tmp_path / "fake_mcts.sh"
    fake = tmp_path / "ok_srv.py"
    fake.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if json.loads(line).get('cmd') == 'quit': break\n"
        "    print(json.dumps({'move_str': 'e2e4', 'blocks': 1, 'sims_total': 4}), flush=True)\n",
        encoding="utf-8",
    )
    fake_bin.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{fake}' \"$@\"\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    cap_out = io.StringIO()
    def _stdin_lines():
        for ln in ("uci\n", "isready\n", "position startpos\n", "go movetime 50\n"):
            yield ln
        deadline = time.monotonic() + 2.0
        while "bestmove" not in cap_out.getvalue() and time.monotonic() < deadline:
            time.sleep(0.01)
        yield "quit\n"
    monkeypatch.setattr(sys, "stdin", _stdin_lines())
    monkeypatch.setattr(sys, "__stdout__", cap_out)
    rc = uci.main(["--binary", str(fake_bin), "--allow-cpu-fallback"])
    assert rc == 0
    txt = cap_out.getvalue()
    assert "gpu_backend_unavailable_falling_back_to_cpu" in txt
    assert "bestmove e2e4" in txt
