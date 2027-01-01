#!/usr/bin/env python3
"""QUARTZ v1.3 Standalone Dual-Model GPU Smoke & Rollback Helper (packaged in C10 release tarball)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess as sp
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch


def _sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> int:
    expected_ver = sys.argv[1]
    root = Path.cwd()
    binary = root / "bin/mcts_demo"
    assert binary.is_file(), f"missing {binary}"
    ver_out = sp.check_output([str(binary), "--version"], text=True).strip()
    assert expected_ver in ver_out, ver_out

    cmds = [
        {"cmd": "version"},
        {"cmd": "move", "game": "tictactoe", "moves": [], "iters": 16, "seed": 7},
        {"cmd": "quit"},
    ]
    out = sp.check_output(
        [str(binary), "--server"],
        input="".join(json.dumps(c) + "\n" for c in cmds),
        text=True,
    )
    v, m = map(json.loads, out.splitlines()[:2])
    assert (
        v["version"] == expected_ver
        and v["api_version"] == "1.1"
        and m["move"] in range(9)
    ), (v, m)

    tree = root / "tree"
    sys.path.insert(0, str(tree))
    use_v13 = expected_ver.startswith("1.3")
    if use_v13:
        from tools.v13.client_v13 import PersistentServerV13
        from tools.v13.worker_v13 import (
            DEFAULT_BATCH_TIERS_173,
            SocketGpuServerV13,
            load_checkpoint_file,
            make_worker173,
        )
    else:
        from tools.quartz174 import arena as a

    lane = "tictactoe"
    probe = dict(
        lane=lane,
        planes=[0.0] * 153,
        legal=list(range(9)),
        player=1,
        n_actions=9,
        ply=0,
        game_id=0,
        visit_probs=[[4, 1.0]],
        action_qs=[[4, 0.0]],
        terminal_z=0.0,
        value_target=0.0,
        finished=True,
        plies=9,
    )
    obs = root / "observers/obs_lofgo_no_tictactoe_plastic_ctm.bin"
    obs_sha = _sha(obs)
    res = {
        "version": v,
        "binary_sha256": _sha(binary),
        "cpu_move": m["move"],
        "gpu": [],
    }
    for ckpt in sorted((root / "models").glob("*.pt")):
        with (
            torch.inference_mode(),
            tempfile.TemporaryDirectory() as td,
            ExitStack() as stack,
        ):
            sock = f"{td}/gpu.sock"
            if use_v13:
                net, h, key = load_checkpoint_file(ckpt)
                worker = make_worker173(
                    net, lane, probe, batch_tiers=DEFAULT_BATCH_TIERS_173
                )
                gpu = SocketGpuServerV13(worker, sock, key, h, protocol_mode="v13")
                stack.callback(gpu.close)
                srv = PersistentServerV13(
                    binary,
                    env={
                        "QUARTZ173_PROD": "1",
                        "Q170_CACHE_FAST": "1",
                        "QUARTZ174_REQUIRE_EVALUATOR": "1",
                    },
                )
                stack.callback(srv.close)
                cfg = srv.send(
                    {
                        "cmd": "configure_prod",
                        "lane": lane,
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
                        "evaluator_path": str(ckpt),
                        "observer_path": str(obs),
                        "require_evaluator": True,
                        "clear_cache": True,
                    }
                )["response"]
                assert (
                    cfg["observer_sha256"] == obs_sha and cfg["weights_digest"] == key
                )
                r_s = srv.send(
                    {
                        "cmd": "move",
                        "game": lane,
                        "moves": [],
                        "controller_mode": "quartz_prod",
                        "budget_scope": "search",
                        "budget_us": 8000,
                        "hard_budget": True,
                        "require_evaluator": True,
                        "seed": 7,
                        "include_visit_probs": True,
                    }
                )["response"]
                r_p8 = srv.send(
                    {
                        "cmd": "move",
                        "game": lane,
                        "moves": [],
                        "controller_mode": "quartz_prod",
                        "budget_scope": "request",
                        "budget_us": 8000,
                        "budget_reserve_us": 1250,
                        "hard_budget": True,
                        "require_evaluator": True,
                        "seed": 8,
                        "include_visit_probs": True,
                    }
                )["response"]
                for r in (r_s, r_p8):
                    assert (
                        r["evaluator_loaded"]
                        and r["evaluator_sha256"] == h
                        and r["weights_digest"] == key
                        and r["observer_sha256"] == obs_sha
                        and r["chosen_idx"] in range(9)
                        and r["visit_probs"]
                    )
                res["gpu"].append(
                    {
                        "model": ckpt.name,
                        "sha256": h,
                        "search_move": r_s["chosen_idx"],
                        "p8_move": r_p8["chosen_idx"],
                        "p8_req_wall_ms": r_p8["request_wall_ms"],
                    }
                )
            else:
                os.environ.update(
                    QUARTZ174_BIN=str(binary),
                    QUARTZ174_RUN=str(root / "work"),
                    Q173_RUN=str(root / "work"),
                    Q173_RUN171=str(root / "models"),
                )
                net, h, key = a.load_checkpoint_file(ckpt)
                worker = a.make_worker173(
                    net, lane, probe, batch_tiers=a.DEFAULT_BATCH_TIERS_173
                )
                gpu = a.SocketGpuServer174(
                    worker, sock, key, h, bin_in=True, bin_out=True, vectorized=True
                )
                stack.callback(gpu.close)
                srv = a.PersistentServer174(
                    binary,
                    env={
                        "QUARTZ173_PROD": "1",
                        "Q170_CACHE_FAST": "1",
                        "QUARTZ174_REQUIRE_EVALUATOR": "1",
                    },
                )
                stack.callback(srv.close)
                cfg, _ = srv.send(
                    {
                        "cmd": "configure_prod",
                        "lane": lane,
                        "gpu_spec": f"bin_io_fast_unix:{sock}",
                        "evaluator_path": str(ckpt),
                        "observer_path": str(obs),
                        "require_evaluator": True,
                        "clear_cache": True,
                    }
                )
                assert (
                    cfg["observer_sha256"] == obs_sha and cfg["weights_digest"] == key
                )
                r, _ = srv.send(
                    {
                        "cmd": "move",
                        "game": lane,
                        "moves": [],
                        "controller_mode": "quartz_prod",
                        "budget_us": 8000,
                        "hard_budget": True,
                        "require_evaluator": True,
                        "seed": 7,
                        "include_visit_probs": True,
                    }
                )
                assert (
                    r["evaluator_loaded"]
                    and r["evaluator_sha256"] == h
                    and r["weights_digest"] == key
                    and r["observer_sha256"] == obs_sha
                    and r["chosen_idx"] in range(9)
                    and r["visit_probs"]
                )
                res["gpu"].append(
                    {"model": ckpt.name, "sha256": h, "search_move": r["chosen_idx"]}
                )
    assert len(res["gpu"]) == 2
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    rc = main()
    if "torch" in sys.modules and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
