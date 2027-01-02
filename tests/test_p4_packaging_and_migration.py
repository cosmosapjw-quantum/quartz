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

    fake = tmp_path / "fake_server.py"
    fake.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('cmd') == 'quit': break\n"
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

    with ExitStack() as stack:
        with pytest.raises(RuntimeError, match="tools.v13"):
            uci.GpuNativeBackend(stack, wrapper, tmp_path / "none.pt", "0" * 64)
