#!/usr/bin/env python3
"""A1_legacy_base reconstruction smoke (P2 rebuild, 2026-12-01).

Builds the A1 search config through the ORIGINAL scripts/controller_sweep.py
code path (build_base_cfg -> build_anchor_candidates -> apply_runtime_overrides
-> load_eval_runtime_overrides_from_model) and runs real searches through the
original NNSearchClient + Rust ``mcts_demo`` server.  Physical NN work is
counted with a forward-pre-hook on the torch module (rows actually evaluated),
logical work with the engine-reported ``evaluator_calls``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QUARTZ_NO_COMPILE", "1")
os.environ.setdefault("QUARTZ_DISABLE_NN_CACHE", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import controller_sweep as cs  # noqa: E402
from quartz import runtime_support as support_mod  # noqa: E402
from quartz.eval_runtime_profile import load_eval_runtime_overrides_from_model  # noqa: E402

MODELS = {
    "41": (
        "/home/cosmosapjw/Dropbox/personal_projects/quartz_kinetic46_confirm_backups/models/seed_41_gen2.pt",
        "d058771b43e948a9dec121be72bc0aa4228b2bdd9d1b52e55ccdc36626ca471b",
    ),
    "101": (
        "/home/cosmosapjw/Dropbox/personal_projects/quartz/results/phase15_stage7/gomoku7/training/seed_101/best.pt",
        "887b8b9d1861857824e1aec6ca46eb8c89551c7ea3af2774becdd905d661d211",
    ),
    "211": (
        "/home/cosmosapjw/Dropbox/personal_projects/quartz/results/phase8c_v4_kl_lucb_stop/gomoku7/models/T1_noS_noVL/seed_11/latest.pt",
        "6363a1205555df223970771e63fd87846b41172e8403e1a38e3983a989839dbb",
    ),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def a1_cfg(iters: int, model_path: str):
    base_cfg, device = cs.build_base_cfg("gomoku7", "cpu", iters_override=iters)
    cand = [
        c for c in cs.build_anchor_candidates(base_cfg) if c["id"] == "A1_legacy_base"
    ][0]
    cfg = cs.apply_runtime_overrides(base_cfg, cand["overrides"])
    cfg.update(load_eval_runtime_overrides_from_model(model_path, str(device)))
    cfg["iters"] = int(iters)
    return cfg, device, cand


def main() -> None:
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    model_id = sys.argv[2] if len(sys.argv) > 2 else "101"
    path, want = MODELS[model_id]
    got = sha256(path)
    assert got == want, (model_id, got, want)
    cfg, device, cand = a1_cfg(iters, path)
    manifest = support_mod.build_search_manifest(cfg)
    print("A1 candidate", json.dumps(cand, sort_keys=True))
    print("manifest", json.dumps(manifest, sort_keys=True, default=str))
    print("manifest_hash", support_mod.search_manifest_hash(cfg))
    client = cs._new_search_client(
        path, cfg, device, str(ROOT / "target/release/mcts_demo")
    )
    rows = {"n": 0, "calls": 0}

    def hook(_m, x):
        rows["n"] += int(x[0].shape[0])
        rows["calls"] += 1

    client.model.register_forward_pre_hook(hook)
    board = np.zeros(49, dtype=np.int8)
    player = 1
    for ply in range(12):
        r0 = dict(rows)
        t0 = time.perf_counter()
        res = client.search_move(board, player, cfg["penalty_mode"])
        dt = time.perf_counter() - t0
        bm = int(res.get("best_move", -1))
        print(
            json.dumps(
                {
                    "ply": ply,
                    "best": bm,
                    "iterations": res.get("iterations"),
                    "evaluator_calls": res.get("evaluator_calls"),
                    "phys_rows": rows["n"] - r0["n"],
                    "phys_batches": rows["calls"] - r0["calls"],
                    "stop": res.get("stop_reason"),
                    "threads": res.get("effective_threads"),
                    "halt_counts": res.get("halt_reason_count"),
                    "wall_ms": round(dt * 1e3, 2),
                    "value": res.get("value"),
                    "p_flip": res.get("p_flip"),
                }
            )
        )
        if bm < 0 or board[bm] != 0:
            break
        board[bm] = player
        player = -player
    client.stop()


if __name__ == "__main__":
    main()
